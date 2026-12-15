"""drum_grid: phase fit to the drums, swing written straight, never adds or removes hits."""
import numpy as np

from musifind_transcribe import drum_grid
from musifind_transcribe.events import DrumEvent


def _groove(bars=8, spb=0.6, swing=0.5, late=0.0):
    """Rock beat: hats on 8ths, kick on 1 and 3, snare on 2 and 4. Returns events, truth q."""
    ev, truth = [], []
    for bar in range(bars):
        for beat in range(4):
            b = bar * 4 + beat
            for frac, q in ((0.0, 0), (swing, 2)):
                t = (b + frac + late) * spb
                ev.append(DrumEvent(onset=t, component="hihat", velocity=80, confidence=0.8, source=""))
                truth.append(b * 4 + q)
            comp = "kick" if beat in (0, 2) else "snare"
            ev.append(DrumEvent(onset=(b + late) * spb, component=comp, velocity=100, confidence=0.9, source=""))
            truth.append(b * 4)
    return ev, truth


def _grid(n=40, spb=0.6):
    return np.arange(-4, n) * spb


def _run(ev, grid):
    # grid index 4 is t=0 (bar 1)
    return drum_grid.refine(ev, grid, bar0=4, bpb=4, guesses=[])


def test_straight_groove_unchanged():
    ev, truth = _groove()
    info = _run(ev, _grid())
    assert [e.start_q for e in ev] == truth
    assert not info.get("swing")


def test_grid_on_offbeats_is_rephased():
    ev, truth = _groove()
    grid = _grid() + 0.3                    # tracker locked onto the "&"
    _run(ev, grid)
    q = np.array([e.start_q for e in ev])
    assert len(set((q - np.array(truth)) % 16)) == 1     # same groove, at most shifted by a bar/beat
    snare = [s % 4 for s, e in zip(q, ev) if e.component == "snare"]
    assert set(snare) == {0}                              # snare on a beat, not on an "&"


def test_swing_written_straight():
    ev, truth = _groove(swing=0.667)
    guesses = []
    info = drum_grid.refine(ev, _grid(), bar0=4, bpb=4, guesses=guesses)
    assert info["swing"] and info["swing_ratio"] > 0.6
    assert [e.start_q for e in ev] == truth
    assert any("Swing" in g for g in guesses)


def test_never_adds_or_removes_hits():
    ev, _ = _groove()
    del ev[10:14]                           # a few missing hits
    n = len(ev)
    info = _run(ev, _grid())
    assert len(ev) == n
    assert info["pattern_gap_count"] >= 1   # reported, not filled in
