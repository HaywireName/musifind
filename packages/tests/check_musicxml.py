"""Structural check of generated MusicXML: every voice in every measure fills the bar
exactly, tab notes have string+fret, percussion notes have instrument ids."""
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict


def check(path):
    root = ET.parse(path).getroot()
    errs = []
    div = int(root.find(".//divisions").text)
    beats = int(root.find(".//time/beats").text)
    bar = div * beats
    is_tab = root.find(".//clef/sign").text == "TAB"
    is_perc = root.find(".//clef/sign").text == "percussion"
    notes = 0
    for m in root.iter("measure"):
        tot = defaultdict(int)
        for n in m.iter("note"):
            if n.find("chord") is not None:
                continue
            v = (n.findtext("staff", "1"), n.findtext("voice"))
            tot[v] += int(n.findtext("duration"))
        for v, d in tot.items():
            if d != bar:
                errs.append(f"measure {m.get('number')} staff/voice {v}: {d} != {bar}")
        for n in m.iter("note"):
            if n.find("rest") is not None:
                continue
            notes += 1
            if is_tab and (n.find(".//string") is None or n.find(".//fret") is None):
                errs.append(f"measure {m.get('number')}: tab note without string/fret")
            if is_perc and n.find("instrument") is None:
                errs.append(f"measure {m.get('number')}: drum note without instrument id")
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
