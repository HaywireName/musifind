"""Key signature and pitch spelling of the piano score (no audio needed).
Run: python -m pytest -q tests/test_piano_spelling.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from musifind_transcribe import spelling  # noqa: E402
from musifind_transcribe.events import NoteEvent  # noqa: E402

QUARTER = 4  # 16ths


def _chords(chords, beat=QUARTER, sec_per_16th=0.125):
    """[[midi, ...], ...] -> NoteEvents, one chord per beat."""
    notes = []
    for k, chord in enumerate(chords):
        for p in chord:
            q = k * beat
            notes.append(NoteEvent(onset=q * sec_per_16th, offset=(q + beat) * sec_per_16th, pitch=p,
                                   velocity=70, confidence=0.9, source="test", start_q=q, dur_q=beat))
    return notes


def _names(notes):
    return {(n.pitch, n.spelled[:2]) for n in notes}


def test_g_sharp_in_a_minor_dominant():
    # i - iv - V - i in A minor; the dominant E-G#-B has a raised 7th: G#, not Ab
    am, dm, e = [45, 57, 60, 64], [50, 57, 62, 65], [40, 56, 59, 64]
    notes = _chords([am, dm, e, am] * 4)
    key = spelling.key_and_spelling(notes, 4)
    assert key["fifths"] == 0 and key["mode"] == "minor"
    assert (56, ("G", 1)) in _names(notes)


def test_b_flat_in_f_major():
    # I - IV - V7 - I in F major: Bb in the IV chord and as the 7th of C7
    f, bb, c7 = [41, 57, 60, 65], [46, 58, 62, 65], [36, 58, 64, 67]
    notes = _chords([f, bb, c7, f] * 4)
    key = spelling.key_and_spelling(notes, 4)
    assert key["fifths"] == -1
    assert {s for p, s in _names(notes) if p % 12 == 10} == {("B", -1)}


def test_secondary_dominant_and_chromatic_passing_tone_in_c_major():
    # establish C major (I-IV-V-I), then I - V/V (D7 needs F#) - V - I, then a rising
    # chromatic passing tone F-F#-G in the melody over IV - V/V - V
    c, f, g = [48, 64, 67, 72], [53, 65, 69, 72], [43, 67, 71, 74]
    d7 = [50, 66, 69, 72]
    line = [[53, 65, 77], [50, 66, 78], [43, 71, 79], [48, 64, 72]]
    notes = _chords([c, f, g, c] * 3 + [c, d7, g, c] + line + [c, f, g, c])
    key = spelling.key_and_spelling(notes, 4)
    assert key["fifths"] == 0
    assert {s for p, s in _names(notes) if p % 12 == 6} == {("F", 1)}


def test_leading_tone_in_f_minor_is_e_natural_not_f_flat():
    # F minor: i - iv - V7 - i; V7 = C-E-G-Bb has the raised 7th E natural (not Fb),
    # and a V/V (G7: G-B-D-F) has B natural (not Cb)
    fm, bbm, c7 = [41, 56, 60, 65], [46, 58, 61, 65], [36, 58, 64, 67]
    g7 = [43, 59, 62, 65]
    notes = _chords([fm, bbm, c7, fm] * 3 + [fm, g7, c7, fm] + [fm, bbm, c7, fm])
    key = spelling.key_and_spelling(notes, 4)
    assert key["fifths"] == -4 and key["mode"] == "minor"
    names = _names(notes)
    assert (64, ("E", 0)) in names and (59, ("B", 0)) in names
    assert (56, ("A", -1)) in names and (61, ("D", -1)) in names


def test_written_octave_follows_the_letter():
    # B#3 sounds as C4 (MIDI 60); Cb4 sounds as B3 (MIDI 59)
    assert spelling.spelled_tuple(60, spelling.name_to_lof("B", 1)) == ("B", 1, 3)
    assert spelling.spelled_tuple(59, spelling.name_to_lof("C", -1)) == ("C", -1, 4)
    assert spelling.lof_to_name(spelling.name_to_lof("F", 2)) == ("F", 2)


def test_enharmonic_key_choice():
    assert spelling.signature_of(3, "minor") == -6      # Eb minor, not D# minor
    assert spelling.signature_of(6, "major") == -6      # Gb major, not F# major
    assert spelling.signature_of(1, "major") == -5      # Db major, not C# major
    assert spelling.signature_of(8, "minor") == 5       # G# minor


def test_empty():
    assert spelling.key_and_spelling([], 4)["fifths"] == 0
