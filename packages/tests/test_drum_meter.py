"""drum_meter: tempo level and bar 1 from the groove (no audio, no model needed)."""
import numpy as np

from musifind_transcribe import drum_meter, rhythm
from musifind_transcribe.events import DrumEvent


def _rock_groove(bpm=100.0, bars=8, start=0.0, jitter=0.01, seed=0):
    """Kick on 1 and 3 (+ the & of 3), snare on 2 and 4, 8th-note hi-hat."""
    rng = np.random.default_rng(seed)
    spb = 60.0 / bpm
    ev = []
    for b in range(bars):
        for k in range(8):                                  # 8ths
            t0 = start + (b * 4 + k / 2) * spb
            ev.append(("hihat", t0))
            if k in (0, 4, 5):
                ev.append(("kick", t0))
            if k in (2, 6):
                ev.append(("snare", t0))
    return [DrumEvent(onset=float(t + rng.normal(0, jitter)), component=c, velocity=90, confidence=0.9,
                      source="x") for c, t in ev]


def _grid(bpm, phase_s, n=80):
    return phase_s + np.arange(-8, n) * 60.0 / bpm


def _check(events, grid, tracker_bpm, true_bpm, bar1_time):
    g = rhythm.extend_grid(grid, events[0].onset - 6, events[-1].onset + 1)
    new_grid, tempo, info = drum_meter.choose(events, g, tracker_bpm, 4)
    assert info["applied"]
    assert abs(tempo / true_bpm - 1) < 0.03, info
    bar = 4 * 60.0 / true_bpm
    ph = ((new_grid[0] - bar1_time) / bar) % 1
    assert min(ph, 1 - ph) < 0.05, (ph, info)


def test_double_time_tracker_is_halved():
    ev = _rock_groove(100, start=1.0)
    _check(ev, _grid(200, 1.0), 200.0, 100.0, 1.0)


def test_downbeat_from_backbeat_when_tracker_phase_is_off():
    ev = _rock_groove(100, start=1.0)
    # tracker beats are right, but nothing says which one is beat 1: start the grid on beat 2
    _check(ev, _grid(100, 1.6), 100.0, 100.0, 1.0)


def test_offbeat_tracker_is_rephased():
    ev = _rock_groove(110, start=0.5)
    _check(ev, _grid(110, 0.5 + 60 / 110 / 2), 110.0, 110.0, 0.5)


def test_not_applied_outside_4_4():
    ev = _rock_groove(100)
    _, _, info = drum_meter.choose(ev, _grid(100, 0.0), 100.0, 3)
    assert not info["applied"]


def test_drum_downbeat_for_shared_context():
    ev = _rock_groove(100, start=1.0)
    beats = 1.0 + np.arange(-1, 40) * 0.6          # beat index 1 is the true downbeat
    phase, conf = drum_meter.drum_downbeat(ev, beats)
    assert phase == 1 and conf > 0.2
