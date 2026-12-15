"""Piano hand separation: which staff (hand) each note goes on.

A small beam search over onset groups, in the spirit of Nakamura et al.'s HMM hand
separation: every chord is cut once into a left-hand (lower) and a right-hand (upper)
part, and the cut that keeps both hands playable (span, five fingers, no crossing) and
close to what they were just playing (voice leading) wins. A plain "middle C" split is
only a soft prior (the region costs), not the rule.
"""
from __future__ import annotations

from collections import defaultdict

MAX_SPAN = 14          # a hand reaches about a 9th/10th; wider is penalised hard
MAX_FINGERS = 5
LH0, RH0 = 48.0, 72.0  # starting hand centres: C3 and C5
# Costs (semitones / 16ths). Tuned on the dev half of the piano benchmark only.
P2 = dict(
    move=0.0625,       # per semitone between a new note and the nearest note the hand
                       # holds or last struck (voice leading inside one hand)
    centre=0.2,        # per semitone the hand's average position moves
    region=0.6118,     # per semitone a note sits on the "wrong" side of its hand's region:
    lh_top=64,         # LH comfortably up to about E4 ...
    rh_bottom=56,      # ... RH down to about A-flat 3
    cross=0.665,       # per semitone a hand passes the other hand's centre
    span=10.64,        # per semitone beyond MAX_SPAN (incl. notes still held)
    fingers=20.0,      # per note beyond five in one hand
    alpha=0.6,         # weight of the old centre when a hand plays again
    rest=11,           # 16ths of silence after which a hand may move freely
    beam=24,
)


def _hand_cost(part, hand, now, other_c, is_lh, p):
    """Cost of one hand striking the sorted pitches `part` at time `now`.
    hand = (centre, last_struck, held[(end, pitch)], last_time)."""
    centre, last, held, t = hand
    c = 0.0
    sounding = [x for e, x in held if e > now]
    ref = sounding + list(last)
    w = 1.0 / (1.0 + max(0, now - t) / p["rest"])   # free to move after a rest
    if ref:
        c += w * p["move"] * sum(min(abs(x - y) for y in ref) for x in part) / len(part)
    c += w * p["centre"] * abs(sum(part) / len(part) - centre)
    allp = sorted(sounding + part)
    span = allp[-1] - allp[0]
    if span > MAX_SPAN:
        c += p["span"] * (span - MAX_SPAN)
    if len(set(allp)) > MAX_FINGERS:
        c += p["fingers"] * (len(set(allp)) - MAX_FINGERS)
    for x in part:
        if is_lh:
            c += p["region"] * max(0, x - p["lh_top"]) + p["cross"] * max(0, x - other_c)
        else:
            c += p["region"] * max(0, p["rh_bottom"] - x) + p["cross"] * max(0, other_c - x)
    return c


def _play(hand, part, durs, now, a):
    centre, last, held, t = hand
    if not part:
        return hand
    held = [h for h in held if h[0] > now] + [(now + d, x) for x, d in zip(part, durs)]
    return (a * centre + (1 - a) * sum(part) / len(part), tuple(part), held, now)


def split_hands(notes, p=None):
    """Set n.staff = 1 (RH / treble) or 2 (LH / bass) on quantized notes (beam search
    over onset groups; each group is cut once into a lower LH part and an upper RH part)."""
    p = {**P2, **(p or {})}
    groups = defaultdict(list)
    for n in notes:
        groups[n.start_q].append(n)
    starts = sorted(groups)
    beam = [(0.0, (LH0, (), [], -999), (RH0, (), [], -999), None)]
    a = p["alpha"]
    for s in starts:
        g = sorted(groups[s], key=lambda n: n.pitch)
        pitches = [n.pitch for n in g]
        durs = [n.dur_q for n in g]
        cand = []
        for cost, lh, rh, back in beam:
            for k in range(len(pitches) + 1):
                c = cost
                if k:
                    c += _hand_cost(pitches[:k], lh, s, rh[0], True, p)
                if k < len(pitches):
                    c += _hand_cost(pitches[k:], rh, s, lh[0], False, p)
                cand.append((c, lh, rh, k, back))
        cand.sort(key=lambda h: h[0])
        seen, beam = set(), []
        for c, lh, rh, k, back in cand:
            nl = _play(lh, pitches[:k], durs[:k], s, a)
            nr = _play(rh, pitches[k:], durs[k:], s, a)
            key = (round(nl[0]), round(nr[0]), nl[1], nr[1])
            if key in seen:
                continue
            seen.add(key)
            beam.append((c, nl, nr, (k, back)))
            if len(beam) >= p["beam"]:
                break
    cuts = []
    back = beam[0][3]
    while back is not None:
        cuts.append(back[0])
        back = back[1]
    cuts.reverse()
    for s, k in zip(starts, cuts):
        for i, n in enumerate(sorted(groups[s], key=lambda n: n.pitch)):
            n.staff = 2 if i < k else 1


def split_staves(notes):
    split_hands(notes)
