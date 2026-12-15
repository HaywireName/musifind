"""TEST STUB ONLY: the streaming transcription API (STREAMING.md) with a fixed 120 bpm 4/4
grid (one bar = 2 s), one segment per bar and one note per transcribed bar."""
import os
import threading

import soundfile as sf

calls = []  # ("grid",) / ("detect", keep_from_s, keep_to_s, offset_s, slice_s) / ("assemble", n_events, final)
_lock = threading.Lock()
_flaky_seen = set()


def prepare_grid(mix_wav):
    info = sf.info(mix_wav)
    dur = info.frames / info.samplerate
    bars = [float(t) for t in range(0, int(dur), 2) if t < dur - 1e-6]
    with _lock:
        calls.append(("grid",))
    return {"tempo_bpm": 120.0, "beats_per_bar": 4, "bar_times": bars + [dur], "duration_s": dur,
            "beat_tracking": "stub", "guesses": []}


def segment_bars(grid, target_s=8.0):
    bt = grid["bar_times"]
    return [{"index": i, "bar_from": i, "bar_to": i + 1, "start_s": bt[i], "end_s": bt[i + 1]}
            for i in range(len(bt) - 1)]


def detect_segment(instrument, stem_wav, offset_s, keep_from_s, keep_to_s, mode="standard", isolation=None):
    info = sf.info(stem_wav)
    slice_s = info.frames / info.samplerate
    with _lock:
        calls.append(("detect", keep_from_s, keep_to_s, offset_s, slice_s))
    fail_at = os.environ.get("STUB_SEGMENT_FAIL")
    if fail_at is not None and abs(float(fail_at) - keep_from_s) < 1e-6:
        raise RuntimeError("stub failure")
    flaky = os.environ.get("STUB_SEGMENT_FLAKY")
    if flaky is not None and abs(float(flaky) - keep_from_s) < 1e-6:
        with _lock:
            first = keep_from_s not in _flaky_seen
            _flaky_seen.add(keep_from_s)
        if first:
            raise RuntimeError("stub flaky failure")
    # Audio given in `isolation` must be the same slice as the stem (song time offset_s).
    iso = isolation or {}
    for other in [iso.get("mix_wav")] + list((iso.get("other_stems") or {}).values()):
        if other:
            assert abs(sf.info(other).frames - info.frames) <= 1, ("misaligned slice", other)
    assert iso.get("mix_wav"), "mix slice missing"
    # The slice must contain the whole kept range.
    assert offset_s <= keep_from_s + 1e-6 and offset_s + slice_s >= keep_to_s - 0.01, (offset_s, slice_s, keep_from_s, keep_to_s)
    return {"events": [{"time": keep_from_s, "pitch": 60, "duration": 0.5}], "engine": {"model": "stub engine"},
            "removed": {"stub_removed": 1}}


def _xml(bt, events, covered):
    ready = []
    measures = []
    for i in range(len(bt) - 1):
        a, b = bt[i], bt[i + 1]
        done = any(c0 <= a + 1e-6 and c1 >= b - 1e-6 for c0, c1 in covered)
        if done:
            ready.append(i + 1)
        has = any(a <= e["time"] < b for e in events)
        body = ('<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note>' if has
                else '<note><rest/><duration>4</duration></note>')
        measures.append(f'<measure number="{i + 1}">{body}</measure>')
    xml = ('<?xml version="1.0"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>X</part-name>'
           '</score-part></part-list><part id="P1">' + "".join(measures) + '</part></score-partwise>')
    return xml, ready


def assemble(instrument, grid, events, covered, mode="standard", final=False, isolation=None,
             engine=None, removed=None, pedal=None):
    with _lock:
        calls.append(("assemble", len(events), final))
    bt = grid["bar_times"]
    xml, ready = _xml(bt, events, covered)
    return {"instrument": instrument, "notes": events, "is_simulated": True, "musicxml": xml,
            "engine": engine, "removed": removed,
            "musicxml_tab": xml if instrument == "guitar" else None,
            "measures": {"total": len(bt) - 1, "ready": ready}}
