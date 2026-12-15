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
# Plain note values as (length in 1/32 of a quarter, type, dots).
# Used for scores written with a finer `divisions` (piano: 24 per quarter, which holds
# 32nds and 8th/16th triplets as whole numbers). With divisions=4 this is exactly _TYPES.
_VALUES_32 = [(128, "whole", 0), (96, "half", 1), (64, "half", 0), (48, "quarter", 1),
              (32, "quarter", 0), (24, "eighth", 1), (16, "eighth", 0), (12, "16th", 1),
              (8, "16th", 0), (4, "32nd", 0)]


def _type_table(div):
    """{duration in divisions: (type, dots)} for plain (non-tuplet) values."""
    if div == SUBDIV:
        return _TYPES
    return {v * div // 32: (t, d) for v, t, d in _VALUES_32 if (v * div) % 32 == 0}


def _trip_table(div):
    """Triplet values (3 in the time of 2): actual length -> written type.
    A triplet 8th lasts a third of a beat but is written with an eighth-note head."""
    out = {}
    for d, td in _type_table(div).items():
        if (2 * d) % 3 == 0 and 2 * d // 3 > 0:
            out[2 * d // 3] = td
    return {d: td for d, td in out.items() if d <= div}   # tuplets stay inside one beat


def _duple_unit(div):
    """Smallest straight value expressible at this resolution (32nd if possible).
    Boundaries off this unit can only be written as triplets."""
    for k in (8, 4, 2, 1):
        if div % k == 0:
            return div // k


def triplet_beats(chords, div):
    """Beats (absolute index) in which some chord starts or ends on a triplet position."""
    du = _duple_unit(div)
    out = set()
    for c in chords:
        for b in (c.start, c.start + c.dur):
            if b % du:
                out.add(b // div)
    return out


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
    spelled: tuple | None = None        # (step, alter, octave) chosen upstream; else key default


@dataclass
class Chord:
    start: int
    dur: int
    heads: list = field(default_factory=list)


def _pieces(start, dur, bar_q=BAR_Q, div=SUBDIV, trip=frozenset()):
    """Split a duration into notatable, beat-respecting tied pieces (2/4, 3/4, 4/4).
    `trip`: beats written as triplets; pieces there never cross the beat."""
    table = _type_table(div)
    allowed = sorted(table, reverse=True)
    trip_allowed = sorted(_trip_table(div), reverse=True) if trip else []
    out = []
    pos, rem = start, dur
    while rem > 0:
        in_bar = pos % bar_q
        to_bar = bar_q - in_bar
        vals = allowed
        if pos // div in trip:
            limit = div - pos % div
            vals = trip_allowed
        elif in_bar == 0:
            limit = bar_q
        elif in_bar == 2 * div and bar_q == 4 * div:
            limit = 2 * div
        elif in_bar % div == 0:
            limit = div          # beats 2 and 4: don't cross the middle of the bar
        else:
            limit = div - (in_bar % div)   # off-beat: run to next beat
        take = min(rem, limit, to_bar)
        if trip and vals is allowed:   # a straight value must stop where a triplet beat starts
            b = pos // div + 1
            while b * div < pos + take:
                if b in trip:
                    take = b * div - pos
                    break
                b += 1
        v = next((a for a in vals if a <= take), take)   # (take: unwritable remainder, kept exact)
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


def _spelling(head, alters):
    if head.spelled is not None:
        return head.spelled
    return spell(head.pitch, 0 if alters is None else alters["_fifths"])


def _tuplet_xml(tup, first_head=True):
    """tup = (actual, normal, normal_type, starts_group, ends_group) or None.
    Returns (time-modification xml, tuplet notations xml)."""
    if not tup:
        return "", ""
    actual, normal, ntype, t_start, t_stop = tup
    tm = (f"<time-modification><actual-notes>{actual}</actual-notes><normal-notes>{normal}"
          f"</normal-notes><normal-type>{ntype}</normal-type></time-modification>")
    nots = ""
    if first_head and t_start:
        nots += '<tuplet type="start" bracket="yes"/>'
    if first_head and t_stop:
        nots += '<tuplet type="stop"/>'
    return tm, nots


def _note_xml(head: Head, start, dur, voice, staff, chord_flag, tie_start, tie_stop,
              acc_state, alters, stem, is_tab, value=None, tup=None):
    o = []
    attr = f' color="{head.color}"' if head.color else ""
    o.append(f"<note{attr}>")
    if chord_flag:
        o.append("<chord/>")
    if head.pitch is not None:
        step, alter, octave = _spelling(head, alters)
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
    t, dots = value or _TYPES[dur]
    o.append(f"<type>{t}</type>" + "<dot/>" * dots)
    tm, tup_nots = _tuplet_xml(tup, not chord_flag)
    # accidental display (standard notation only)
    if head.pitch is not None and not is_tab and not tie_stop:
        step, alter, octave = _spelling(head, alters)
        key = (step, octave)
        current = acc_state.get(key, alters[step])
        if current != alter:
            name = {2: "double-sharp", 1: "sharp", -1: "flat", -2: "flat-flat", 0: "natural"}[alter]
            o.append(f"<accidental>{name}</accidental>")
            acc_state[key] = alter
    o.append(tm)
    if stem and not is_tab:
        o.append(f"<stem>{stem}</stem>")
    if head.notehead or head.low_conf or head.color or head.display is not None:
        nattr = ' parentheses="yes"' if head.low_conf else ""
        if head.color:
            nattr += f' color="{head.color}"'
        o.append(f"<notehead{nattr}>{head.notehead or 'normal'}</notehead>")
    o.append(f"<staff>{staff}</staff>")
    nots = [tup_nots] if tup_nots else []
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


def _rest_xml(dur, voice, staff, hidden, measure_rest=False, value=None, tup=None):
    vis = ' print-object="no"' if hidden else ""
    if measure_rest:   # whole-bar rest: no <type>, renderer centres it
        return (f'<note{vis}><rest measure="yes"/><duration>{dur}</duration><voice>{voice}</voice>'
                f"<staff>{staff}</staff></note>")
    t, dots = value or _TYPES[dur]
    rest = '<rest measure="yes"/>' if measure_rest else "<rest/>"
    tm, tup_nots = _tuplet_xml(tup)
    return (f"<note{vis}>{rest}<duration>{dur}</duration><voice>{voice}</voice>"
            f"<type>{t}</type>" + "<dot/>" * dots + tm + f"<staff>{staff}</staff>"
            + (f"<notations>{tup_nots}</notations>" if tup_nots else "") + "</note>")


def _value_and_tuplet(seq, i, div, trip):
    """Written value (type, dots) and tuplet info for piece i of a voice's measure."""
    ps, pd = seq[i][0], seq[i][1]
    beat = ps // div
    if beat not in trip:
        return _type_table(div).get(pd, _nearest_value(pd, _type_table(div))), None
    table = _trip_table(div)
    group = [p for p in seq if p[0] // div == beat]
    # six 16th-triplets read as a sextuplet; anything else as "3 in the time of 2" 8ths
    six = all(p[1] * 6 <= div for p in group)
    tup = (6, 4, "16th") if six else (3, 2, "eighth")
    first = i == 0 or seq[i - 1][0] // div != beat
    last = i == len(seq) - 1 or seq[i + 1][0] // div != beat
    return table.get(pd, _nearest_value(pd, table)), tup + (first, last)


def _nearest_value(d, table):
    """Fallback for a length no single value expresses (should not happen with a
    consistent grid): the written value closest to it, so the XML stays valid."""
    return table[min(table, key=lambda k: abs(k - d))]


def write_score(path=None, *, beats=4, title, part_name, staves, fifths, tempo_bpm,
                instruments=None, source_note="", tab_tuning=None, abbreviation="",
                divisions=DIVISIONS):
    """staves: list of dicts {clef: (sign, line, octave_change), chords: [Chord], kind}
    kind in {"pitched", "tab", "percussion"}.
    divisions: chord start/dur units per quarter (default 4 = 16ths). With a finer value
    (e.g. 24) beats whose notes start or end on triplet positions are written as triplets."""
    div = divisions
    BAR_Q = beats * div  # noqa: N806  (shadows the 4/4 default)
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

    for m in range(n_meas):
        m_start, m_end = m * BAR_Q, (m + 1) * BAR_Q
        w.add(f'<measure number="{m + 1}">')
        if m == 0:
            a = [f"<attributes><divisions>{div}</divisions>"]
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
                trip = triplet_beats(v, div) if div != SUBDIV else frozenset()
                seq = []   # (pos, dur, chord or None for a rest, tie_stop, tie_start)
                for c in in_m:
                    cs = max(c.start, m_start)
                    if cs > pos:
                        seq += [(rs, d, None, False, False) for rs, d in _pieces(pos, cs - pos, BAR_Q, div, trip)]
                        pos = cs
                    ce = min(c.start + c.dur, m_end)
                    for ps, pd in _pieces(c.start, c.dur, BAR_Q, div, trip):
                        if ps < m_start or ps >= m_end:
                            continue
                        seq.append((ps, pd, c, ps > c.start, ps + pd < c.start + c.dur))
                    pos = ce
                if pos < m_end:
                    seq += [(rs, d, None, False, False) for rs, d in _pieces(pos, m_end - pos, BAR_Q, div, trip)]
                for i, (ps, pd, c, tie_stop, tie_start) in enumerate(seq):
                    flush(ps)
                    value, tup = None, None
                    if div != SUBDIV:
                        value, tup = _value_and_tuplet(seq, i, div, trip)
                    if c is None:
                        w.add(_rest_xml(pd, voice_no, staff_no, hidden=(vi > 0), value=value, tup=tup))
                        continue
                    for hi, h in enumerate(sorted(c.heads, key=lambda h: (h.pitch or 0))):
                        w.add(_note_xml(h, ps, pd, voice_no, staff_no, hi > 0, tie_start,
                                        tie_stop, acc_state, alters, stem, is_tab, value, tup))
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
