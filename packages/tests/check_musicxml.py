"""Structural check of generated MusicXML: every voice in every measure fills the bar
exactly, tab notes have string+fret, percussion notes have instrument ids."""
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict


TYPE_DIVS = {"whole": 16, "half": 8, "quarter": 4, "eighth": 2, "16th": 1}   # with divisions=4


def check(path):
    """Returns (number of sounding notes, [problems]).

    Checks: every voice of every measure adds up to the bar (notes, rests and <forward>
    space tagged with that voice; a voiceless <forward> of a whole bar is a repeat bar),
    note <type>/<dot> agree with <duration>, beams open and close inside one voice and
    measure, tab notes have string+fret, percussion notes have instrument ids."""
    root = ET.parse(path).getroot()
    errs = []
    div = int(root.find(".//divisions").text)
    beats = int(root.find(".//time/beats").text)
    bar = div * beats
    is_tab = root.find(".//clef/sign").text == "TAB"
    is_perc = root.find(".//clef/sign").text == "percussion"
    notes = 0
    for m in root.iter("measure"):
        num = m.get("number")
        tot = defaultdict(int)
        whole_bar_space = False
        open_beams = defaultdict(int)
        for el in m:
            if el.tag == "forward":
                d = int(el.findtext("duration"))
                if el.find("voice") is None:
                    whole_bar_space = whole_bar_space or d == bar
                else:
                    tot[(el.findtext("staff", "1"), el.findtext("voice"))] += d
            if el.tag != "note":
                continue
            n = el
            v = (n.findtext("staff", "1"), n.findtext("voice"))
            dur = int(n.findtext("duration"))
            if n.find("chord") is None:
                tot[v] += dur
                for b in n.findall("beam"):
                    key = (v, b.get("number"))
                    if b.text == "begin":
                        open_beams[key] += 1
                    elif b.text == "end":
                        open_beams[key] -= 1
                    if open_beams[key] not in (0, 1):
                        errs.append(f"measure {num} voice {v}: beam {b.get('number')} {b.text} out of order")
            t = n.findtext("type")
            if t and div == 4:
                want = TYPE_DIVS.get(t, 0) * (1.75 if len(n.findall("dot")) == 2 else
                                               1.5 if n.findall("dot") else 1)
                if want != dur:
                    errs.append(f"measure {num}: <type>{t}</type> with {len(n.findall('dot'))} dot(s) "
                                f"but duration {dur}")
        for key, o in open_beams.items():
            if o:
                errs.append(f"measure {num} voice {key[0]}: beam {key[1]} left open")
        if not tot and not whole_bar_space:
            errs.append(f"measure {num}: empty")
        for v, d in tot.items():
            if d != bar:
                errs.append(f"measure {num} staff/voice {v}: {d} != {bar}")
        for n in m.iter("note"):
            if n.find("rest") is not None:
                continue
            notes += 1
            if is_tab and (n.find(".//string") is None or n.find(".//fret") is None):
                errs.append(f"measure {num}: tab note without string/fret")
            if is_perc and n.find("instrument") is None:
                errs.append(f"measure {num}: drum note without instrument id")
    return notes, errs


if __name__ == "__main__":
    bad = 0
    for p in sys.argv[1:]:
        n, errs = check(p)
        print(f"{p}: {n} notes, {len(errs)} problems")
        for e in errs[:5]:
            print("   ", e)
        bad += bool(errs)
    sys.exit(1 if bad else 0)
