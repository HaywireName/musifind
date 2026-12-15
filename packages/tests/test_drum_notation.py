"""Drum notation tests (no audio models needed). Run: python -m pytest -q tests/test_drum_notation.py

Builds drum hits on the 16th grid, writes them through core._drums_score and checks the
MusicXML against standard drum-set notation: hands stems up / feet stems down, bars that
add up, beams by beat, ride vs crash spelling, one-bar repeats, and no invented notes."""
import os
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from musifind_transcribe import core  # noqa: E402
from musifind_transcribe.events import DrumEvent  # noqa: E402
from tests.check_musicxml import check  # noqa: E402


def _ev(q, comp, conf=0.9):
    return DrumEvent(onset=q * 0.125, component=comp, velocity=90, confidence=conf, source="x.wav", start_q=q)


def _rock_bar(b, bpb=4, ride=False, extra=()):
    bar = bpb * 4
    o = b * bar
    ev = [_ev(o + q, "cymbal" if ride else "hihat") for q in range(0, bar, 2)]
    ev += [_ev(o + q, "snare") for q in range(4, bar, 8)]
    ev += [_ev(o + q, "kick") for q in (0, 10) if q < bar]
    ev += [_ev(o + q, c) for q, c in extra]   # extra: positions inside the bar
    return ev


def _write(events, bpb=4):
    res = core._drums_score(events, 100.0, "x.wav", {}, [], bpb)
    d = tempfile.mkdtemp()
    p = os.path.join(d, "d.musicxml")
    with open(p, "w") as f:
        f.write(res["musicxml"])
    return res, p, ET.parse(p).getroot()


def test_bars_add_up_and_voices():
    ev = []
    for b in range(4):
        ev += _rock_bar(b, extra=[(13, "snare"), (7, "tom")] if b % 2 else [])
    res, p, root = _write(ev)
    n, errs = check(p)
    assert not errs, errs
    for note in root.iter("note"):
        if note.find("rest") is not None:
            continue
        inst = note.find("instrument").get("id")
        voice, stem = note.findtext("voice"), note.findtext("stem")
        if inst.endswith("kick"):
            assert (voice, stem) == ("2", "down")
        else:
            assert (voice, stem) == ("1", "up")
    # feet-voice gaps are blank space, not rests
    assert not [r for r in root.iter("note") if r.find("rest") is not None and r.findtext("voice") == "2"]


def test_beams_by_beat():
    ev = _rock_bar(0) + [_ev(16 + q, "snare") for q in range(16)]  # bar 2: straight 16ths
    res, p, root = _write(ev)
    assert not check(p)[1]
    m2 = root.findall(".//measure")[1]
    first_level = [n.findtext("beam[@number='1']") for n in m2.iter("note")
                   if n.find("chord") is None and n.findtext("voice") == "1"]
    assert first_level == ["begin", "continue", "continue", "end"] * 4
    m1 = root.findall(".//measure")[0]
    hh = [n for n in m1.iter("note") if n.findtext("voice") == "1" and n.find("chord") is None]
    assert [n.findtext("type") for n in hh] == ["eighth"] * 8
    assert [n.findtext("beam[@number='1']") for n in hh] == ["begin", "end"] * 4


def test_ride_vs_crash():
    ev = _rock_bar(0, ride=True) + _rock_bar(1, ride=True) + _rock_bar(2)   # ride, then hi-hat
    ev += [_ev(48, "cymbal"), _ev(48, "kick")]            # lone accent on the next downbeat
    res, p, root = _write(ev)
    written = {(e["start_q"], e["written_as"]) for e in res["drum_events"] if e["component"] == "cymbal"}
    assert (48, "crash") in written
    assert all(w == "ride" for q, w in written if q < 48)
    assert any("ride" in c for c in res["notation_choices"])


def test_repeat_signs_and_no_invented_notes():
    ev = []
    for b in range(5):
        ev += _rock_bar(b)
    res, p, root = _write(ev)
    assert not check(p)[1]
    assert res["notation_report"]["measure_repeats"] == 4
    reps = root.findall(".//measure-repeat")
    assert reps[0].get("type") == "start"
    written = [n for n in root.iter("note") if n.find("rest") is None]
    assert len(written) == len({(e.start_q, e.written_as) for e in ev if e.start_q < 16})
    # a bar that differs breaks the repeat
    ev = _rock_bar(0) + _rock_bar(1) + _rock_bar(2, extra=[(15, "snare")]) + _rock_bar(3)
    res, p, root = _write(ev)
    assert res["notation_report"]["measure_repeats"] == 1
    types = [r.get("type") for r in root.findall(".//measure-repeat")]
    assert types == ["start", "stop"]


def test_waltz_and_low_confidence():
    ev = []
    for b in range(3):
        ev += _rock_bar(b, bpb=3)
    ev.append(_ev(3 * 12 + 5, "snare", conf=0.2))
    res, p, root = _write(ev, bpb=3)
    assert not check(p)[1]
    assert root.findtext(".//time/beats") == "3"
    paren = [n for n in root.iter("notehead") if n.get("parentheses") == "yes"]
    assert len(paren) == 1


def test_duplicate_hits_one_notehead():
    ev = _rock_bar(0) + [_ev(4, "snare", conf=0.5)]
    res, p, root = _write(ev)
    assert not check(p)[1]
    snares = [n for n in root.iter("note") if (n.find("instrument") is not None
                                                and n.find("instrument").get("id") == "P1-snare")]
    assert len(snares) == 2
