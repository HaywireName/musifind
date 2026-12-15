"""Minimal, dependency-free MusicXML 4.0 writer for MusiFind scores.

Handles: measures (4/4), multiple staves, up to two voices per staff, chords, ties
across beats and bar lines, rests, key signatures, accidentals, guitar TAB staves,
percussion (unpitched) staves, and colouring of low-confidence notes.

We write the XML ourselves (rather than via music21) because music21's export of
TAB technical marks and unpitched percussion is unreliable, and the renderer
(OpenSheetMusicDisplay or similar) needs exactly these elements.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from xml.sax.saxutils import escape

from .keys import spell, key_alters
from .rhythm import BAR_Q, SUBDIV

DIVISIONS = SUBDIV  # divisions per quarter note -> 1 division = one 16th
LOW_CONF_COLOR = "#E8590C"

_TYPES = {16: ("whole", 0), 12: ("half", 1), 8: ("half", 0), 6: ("quarter", 1),
          4: ("quarter", 0), 3: ("eighth", 1), 2: ("eighth", 0), 1: ("16th", 0)}
_ALLOWED = sorted(_TYPES, reverse=True)


@dataclass
class Head:
    """One notehead inside a chord."""
    pitch: int | None = None            # pitched
    display: tuple | None = None        # unpitched: (step, octave)
    instrument: str | None = None       # unpitched instrument id
    notehead: str | None = None         # e.g. "x"
    string: int | None = None
    fret: int | None = None
    color: str | None = None
    low_conf: bool = False              # drawn with parentheses (and colour)


@dataclass
class Chord:
    start: int
    dur: int
    heads: list = field(default_factory=list)


def _pieces(start, dur, bar_q=BAR_Q):
    """Split a duration into notatable, beat-respecting tied pieces (4/4 or 3/4)."""
    out = []
    pos, rem = start, dur
    while rem > 0:
        in_bar = pos % bar_q
        to_bar = bar_q - in_bar
        if in_bar == 0:
            limit = bar_q
        elif in_bar == 8 and bar_q == 16:
            limit = 8
        elif in_bar % SUBDIV == 0:
            limit = SUBDIV          # beats 2 and 4: don't cross the middle of the bar
        else:
            limit = SUBDIV - (in_bar % SUBDIV)   # off-beat: run to next beat
        take = min(rem, limit, to_bar)
        v = next(a for a in _ALLOWED if a <= take)
        out.append((pos, v))
        pos += v
        rem -= v
    return out


def allocate_voices(chords, max_voices=2):
    """Assign chords on one staff to voices so that no voice overlaps itself.
    If all voices are busy, the earliest-ending sounding chord is shortened (and the
    truncation is counted so it can be reported)."""
    voices = [[] for _ in range(max_voices)]
    truncated = 0
    for c in sorted(chords, key=lambda c: (c.start, -c.dur)):
        placed = False
        for v in voices:
            if not v or v[-1].start + v[-1].dur <= c.start:
                v.append(c)
                placed = True
                break
        if not placed:
            v = min(voices, key=lambda v: v[-1].start + v[-1].dur)
            last = v[-1]
            if last.start == c.start:   # same onset, different length: merge into chord
                last.heads.extend(c.heads)
                last.dur = min(last.dur, c.dur)
                continue
            last.dur = c.start - last.start
            truncated += 1
            v.append(c)
    return [v for v in voices if v], truncated


def build_chords(items, legato_fill=0):
    """items: list of (start, dur, Head).

    Notes starting together become one chord when their lengths are similar (within
    1.5x); a note held much longer than the others gets its own chord (it will go to a
    second voice). legato_fill > 0 extends each chord to the next onset when the gap is
    at most that many 16ths (used for guitar, where model note-ends are unreliable and
    strings usually ring)."""
    by_start = defaultdict(list)
    for s, d, h in items:
        by_start[s].append((d, h))
    chords = []
    for s in sorted(by_start):
        group = sorted(by_start[s], key=lambda x: x[0])
        cluster = [group[0]]
        for d, h in group[1:]:
            if d <= cluster[0][0] * 1.5:
                cluster.append((d, h))
            else:
                chords.append(Chord(s, max(x[0] for x in cluster), [x[1] for x in cluster]))
                cluster = [(d, h)]
        chords.append(Chord(s, max(x[0] for x in cluster), [x[1] for x in cluster]))
    if legato_fill:
        starts = sorted({c.start for c in chords})
        nxt = {a: b for a, b in zip(starts, starts[1:])}
        for c in chords:
            n = nxt.get(c.start)
            if n is not None and 0 < n - (c.start + c.dur) <= legato_fill:
                c.dur = n - c.start
    return chords


class _Writer:
    def __init__(self):
        self.lines = []

    def add(self, s):
        self.lines.append(s)


def _note_xml(head: Head, start, dur, voice, staff, chord_flag, tie_start, tie_stop,
              acc_state, alters, stem, is_tab, beams=""):
    o = []
    attr = f' color="{head.color}"' if head.color else ""
    o.append(f"<note{attr}>")
    if chord_flag:
        o.append("<chord/>")
    if head.pitch is not None:
        step, alter, octave = spell(head.pitch, 0 if alters is None else alters["_fifths"])
        o.append(f"<pitch><step>{step}</step>" + (f"<alter>{alter}</alter>" if alter else "")
                 + f"<octave>{octave}</octave></pitch>")
    else:
        ds, do = head.display
        o.append(f"<unpitched><display-step>{ds}</display-step>"
                 f"<display-octave>{do}</display-octave></unpitched>")
    o.append(f"<duration>{dur}</duration>")
    if head.instrument:
        o.append(f'<instrument id="{head.instrument}"/>')
    if tie_stop:
        o.append('<tie type="stop"/>')
    if tie_start:
        o.append('<tie type="start"/>')
    o.append(f"<voice>{voice}</voice>")
    t, dots = _TYPES[dur]
    o.append(f"<type>{t}</type>" + "<dot/>" * dots)
    # accidental display (standard notation only)
    if head.pitch is not None and not is_tab and not tie_stop:
        step, alter, octave = spell(head.pitch, alters["_fifths"])
        key = (step, octave)
        current = acc_state.get(key, alters[step])
        if current != alter:
            name = {1: "sharp", -1: "flat", 0: "natural"}[alter]
            o.append(f"<accidental>{name}</accidental>")
            acc_state[key] = alter
    if stem and not is_tab:
        o.append(f"<stem>{stem}</stem>")
    if head.notehead or head.low_conf or head.color or head.display is not None:
        nattr = ' parentheses="yes"' if head.low_conf else ""
        if head.color:
            nattr += f' color="{head.color}"'
        o.append(f"<notehead{nattr}>{head.notehead or 'normal'}</notehead>")
    o.append(f"<staff>{staff}</staff>")
    o.append(beams)
    nots = []
    if tie_stop:
        nots.append('<tied type="stop"/>')
    if tie_start:
        nots.append('<tied type="start"/>')
    if is_tab and head.string is not None:
        nots.append(f"<technical><string>{head.string}</string><fret>{head.fret}</fret></technical>")
    if nots:
        o.append("<notations>" + "".join(nots) + "</notations>")
    o.append("</note>")
    return "".join(o)


def _rest_xml(dur, voice, staff, hidden, measure_rest=False):
    vis = ' print-object="no"' if hidden else ""
    if measure_rest:   # whole-bar rest: no <type>, renderer centres it
        return (f'<note{vis}><rest measure="yes"/><duration>{dur}</duration><voice>{voice}</voice>'
                f"<staff>{staff}</staff></note>")
    t, dots = _TYPES[dur]
    rest = '<rest measure="yes"/>' if measure_rest else "<rest/>"
    return (f"<note{vis}>{rest}<duration>{dur}</duration><voice>{voice}</voice>"
            f"<type>{t}</type>" + "<dot/>" * dots + f"<staff>{staff}</staff></note>")


def beam_marks(items, beat_q=SUBDIV):
    """Beam 8ths and 16ths of one voice by beat (standard drum-set and pop notation).

    items: [(pos, dur, is_rest)] in time order for one voice in one measure.
    Returns {pos: '<beam number="1">..</beam>...'} for notes that are beamed. A group is
    the run of consecutive shorter-than-a-quarter notes inside one beat; a rest ends it.
    Level 2 beams join consecutive 16ths; a lone 16th gets a hook."""
    out = {}
    groups, cur = [], []
    for pos, dur, is_rest in items:
        if is_rest or dur >= beat_q or (cur and pos // beat_q != cur[-1][0] // beat_q):
            if len(cur) > 1:
                groups.append(cur)
            cur = []
        if not is_rest and dur < beat_q:
            cur.append((pos, dur))
    if len(cur) > 1:
        groups.append(cur)
    for g in groups:
        n = len(g)
        for i, (pos, dur) in enumerate(g):
            b1 = "begin" if i == 0 else ("end" if i == n - 1 else "continue")
            marks = f'<beam number="1">{b1}</beam>'
            if dur == 1:   # 16th: second beam
                prev16 = i > 0 and g[i - 1][1] == 1
                next16 = i < n - 1 and g[i + 1][1] == 1
                if prev16 and next16:
                    b2 = "continue"
                elif next16:
                    b2 = "begin"
                elif prev16:
                    b2 = "end"
                else:
                    b2 = "forward hook" if i == 0 else "backward hook"
                marks += f'<beam number="2">{b2}</beam>'
            out[pos] = marks
    return out


def write_score(path=None, *, beats=4, title, part_name, staves, fifths, tempo_bpm,
                instruments=None, source_note="", tab_tuning=None, abbreviation=""):
    """staves: list of dicts {clef: (sign, line, octave_change), chords: [Chord], kind}
    kind in {"pitched", "tab", "percussion"}."""
    BAR_Q = beats * SUBDIV  # noqa: N806  (shadows the 4/4 default)
    alters = key_alters(fifths)
    alters["_fifths"] = fifths
    n_staves = len(staves)
    # voices per staff
    staff_voices = []
    report = {"truncated_for_voicing": 0}
    for si, st in enumerate(staves):
        if "fixed_voices" in st:      # caller decides voices (drums: hands up, feet down)
            vs = []
            for chords in st["fixed_voices"]:
                v, tr = allocate_voices(chords, max_voices=1)
                report["truncated_for_voicing"] += tr
                vs.append(v[0] if v else [])
            if not vs or not vs[0]:   # keep voice 1 present for rests
                vs = [v for v in vs if v] or [[]]
        else:
            vs, tr = allocate_voices(st["chords"], max_voices=st.get("max_voices", 2))
            report["truncated_for_voicing"] += tr
            vs = vs or [[]]
        staff_voices.append(vs)
    end = 0
    for vs in staff_voices:
        for v in vs:
            for c in v:
                end = max(end, c.start + c.dur)
    n_meas = max(1, -(-end // BAR_Q))

    w = _Writer()
    w.add('<?xml version="1.0" encoding="UTF-8" standalone="no"?>')
    w.add('<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
          '"http://www.musicxml.org/dtds/partwise.dtd">')
    w.add('<score-partwise version="4.0">')
    w.add(f"<work><work-title>{escape(title)}</work-title></work>")
    w.add("<identification><encoding><software>MusiFind transcription step</software>"
          "</encoding>" + (f"<miscellaneous><miscellaneous-field name=\"source\">"
                           f"{escape(source_note)}</miscellaneous-field></miscellaneous>"
                           if source_note else "") + "</identification>")
    w.add("<part-list>")
    w.add(f'<score-part id="P1"><part-name>{escape(part_name)}</part-name>'
          + (f"<part-abbreviation>{escape(abbreviation)}</part-abbreviation>" if abbreviation else ""))
    for iid, iname, midi_unpitched in (instruments or []):
        w.add(f'<score-instrument id="{iid}"><instrument-name>{escape(iname)}</instrument-name></score-instrument>')
    for iid, iname, midi_unpitched in (instruments or []):
        w.add(f'<midi-instrument id="{iid}"><midi-channel>10</midi-channel>'
              f"<midi-unpitched>{midi_unpitched + 1}</midi-unpitched></midi-instrument>")  # 1-based
    w.add("</score-part></part-list>")
    w.add('<part id="P1">')

    # Drum style (percussion staves that ask for it): beams by beat, the feet voice's gaps
    # left as invisible space (<forward>) instead of rests, and one-bar repeat signs for bars
    # identical to the bar before.
    drum_style = any(st.get("drum_style") for st in staves)
    repeat_bars = set()
    if drum_style and len(staves) == 1 and staves[0].get("measure_repeats"):
        prev = None
        for m in range(n_meas):
            ms, me = m * BAR_Q, (m + 1) * BAR_Q
            sig = tuple(tuple((c.start - ms, c.dur, tuple(sorted(
                (h.display, h.instrument, h.notehead, h.low_conf, h.color) for h in c.heads)))
                for c in v if ms <= c.start < me) for v in staff_voices[0])
            if any(c.start < ms < c.start + c.dur for v in staff_voices[0] for c in v):
                sig = None    # something is tied into this bar: write it out
            if m > 0 and sig and any(sig) and sig == prev:
                repeat_bars.add(m)
            prev = sig
    report["measure_repeats"] = len(repeat_bars)

    for m in range(n_meas):
        m_start, m_end = m * BAR_Q, (m + 1) * BAR_Q
        w.add(f'<measure number="{m + 1}">')
        if m in repeat_bars or (m - 1) in repeat_bars:
            rep_start = m in repeat_bars and (m - 1) not in repeat_bars
            rep_stop = m not in repeat_bars
            if rep_start or rep_stop:
                ms = ('<measure-repeat type="start" slashes="1">1</measure-repeat>' if rep_start
                      else '<measure-repeat type="stop"/>')
                w.add(f"<attributes><measure-style>{ms}</measure-style></attributes>")
        if m in repeat_bars:
            # the repeat sign stands for the previous bar's notes (MIDI and the notes list
            # still have every hit); the bar itself holds only invisible space
            w.add(f"<forward><duration>{BAR_Q}</duration></forward>")
            w.add("</measure>")
            continue
        if m == 0:
            a = [f"<attributes><divisions>{DIVISIONS}</divisions>"]
            if staves[0]["kind"] != "percussion":
                a.append(f"<key><fifths>{fifths}</fifths></key>")
            a.append(f"<time><beats>{beats}</beats><beat-type>4</beat-type></time>")
            if n_staves > 1:
                a.append(f"<staves>{n_staves}</staves>")
            for si, st in enumerate(staves):
                sign, line, octch = st["clef"]
                num = f' number="{si + 1}"' if n_staves > 1 else ""
                a.append(f"<clef{num}><sign>{sign}</sign>" + (f"<line>{line}</line>" if sign != "percussion" else "")
                         + (f"<clef-octave-change>{octch}</clef-octave-change>" if octch else "")
                         + "</clef>")
                if st["kind"] == "tab" and tab_tuning:
                    a.append(f'<staff-details{num}><staff-lines>{len(tab_tuning)}</staff-lines>')
                    for li, (step, octv) in enumerate(reversed(tab_tuning)):
                        a.append(f'<staff-tuning line="{li + 1}"><tuning-step>{step}</tuning-step>'
                                 f"<tuning-octave>{octv}</tuning-octave></staff-tuning>")
                    a.append("</staff-details>")
                elif st["kind"] == "percussion":
                    a.append(f"<staff-details{num}><staff-lines>5</staff-lines></staff-details>")
            a.append("</attributes>")
            w.add("".join(a))
            w.add('<direction placement="above"><direction-type><metronome>'
                  f"<beat-unit>quarter</beat-unit><per-minute>{round(tempo_bpm)}</per-minute>"
                  f'</metronome></direction-type><sound tempo="{round(tempo_bpm, 1)}"/></direction>')
        first_in_measure = True
        for si, (st, vs) in enumerate(zip(staves, staff_voices)):
            staff_no = si + 1
            is_tab = st["kind"] == "tab"
            acc_state = {}
            used_any = False
            for vi, v in enumerate(vs):
                voice_no = si * 4 + vi + 1
                in_m = [c for c in v if c.start < m_end and c.start + c.dur > m_start]
                if vi > 0 and not in_m:
                    continue  # no need to write an empty secondary voice
                if not first_in_measure:
                    w.add(f"<backup><duration>{BAR_Q}</duration></backup>")
                first_in_measure = False
                used_any = True
                stem = None
                if len(vs) > 1:
                    stem = "up" if vi == 0 else "down"
                if st.get("stem"):
                    stem = st["stem"][vi] if vi < len(st["stem"]) else stem
                pos = m_start
                dirs = sorted(st.get("directions", [])) if vi == 0 else []

                def flush(upto):
                    while dirs and dirs[0][0] <= upto:
                        q, dxml = dirs.pop(0)
                        if m_start <= q < m_end:
                            w.add(dxml.replace("{staff}", str(staff_no)))
                dirs = [d for d in dirs if m_start <= d[0] < m_end]
                if not in_m and vi == 0:
                    flush(m_end)
                    w.add(_rest_xml(BAR_Q, voice_no, staff_no, False, measure_rest=True))
                    continue
                # walk the bar once: rests for gaps, (tied) pieces for chords
                seq = []
                for c in in_m:
                    cs = max(c.start, m_start)
                    if cs > pos:
                        for rs, d in _pieces(pos, cs - pos, BAR_Q):
                            seq.append((rs, d, None, False, False))
                        pos = cs
                    ce = min(c.start + c.dur, m_end)
                    for ps, pd in _pieces(c.start, c.dur, BAR_Q):
                        if ps < m_start or ps >= m_end:
                            continue
                        seq.append((ps, pd, c, ps + pd < c.start + c.dur, ps > c.start))
                    pos = ce
                if pos < m_end:
                    for rs, d in _pieces(pos, m_end - pos, BAR_Q):
                        seq.append((rs, d, None, False, False))
                drum_st = bool(st.get("drum_style"))
                beams = beam_marks([(ps - m_start, pd, c is None) for ps, pd, c, _, _ in seq]) if drum_st else {}
                for ps, pd, c, tie_start, tie_stop in seq:
                    flush(ps)
                    if c is None:
                        if drum_st and vi > 0:   # feet voice: gap is silent space, not a rest
                            w.add(f"<forward><duration>{pd}</duration><voice>{voice_no}</voice>"
                                  f"<staff>{staff_no}</staff></forward>")
                        else:
                            w.add(_rest_xml(pd, voice_no, staff_no, hidden=(vi > 0)))
                        continue
                    bm = beams.get(ps - m_start, "")
                    for hi, h in enumerate(sorted(c.heads, key=lambda h: (h.pitch or 0))):
                        w.add(_note_xml(h, ps, pd, voice_no, staff_no, hi > 0, tie_start,
                                        tie_stop, acc_state, alters, stem, is_tab, beams=bm))
                flush(m_end)
            assert used_any
        w.add("</measure>")
    w.add("</part></score-partwise>")
    xml = "\n".join(w.lines)
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write(xml)
    report["measures"] = n_meas
    return xml, report
