"""Streaming transcription: fixed beat grid up front, per-segment event detection, and a
cheap re-assembly of the score after every segment (see STREAMING.md).

    prepare_grid(mix_wav) -> dict
    segment_bars(grid, target_s=8.0) -> list[dict]
    cut_segment(wav, seg, out_path, context_s=1.0) -> dict      (helper for the backend)
    detect_segment(instrument, stem_wav, offset_s, keep_from_s, keep_to_s,
                   mode="standard", isolation=None) -> dict
    assemble(instrument, grid, events, covered, mode="standard", final=False,
             isolation=None, engine=None, removed=None) -> dict

The per-note logic (engines, range / confidence / ghost / cross-stem / attribution
filters, score writing) is the same code transcribe() uses (imported from core), so a
final assemble over the whole song matches transcribe() up to segment-edge effects.

Thread safety: detect_segment may run in several threads at once. Model construction
(lru_cache'd in engines.py) is done once under a lock. Basic Pitch (onnxruntime) and
Transkun (torch, eval/no_grad) inference run concurrently. The high-resolution guitar
model and ADTOF are run under a per-engine lock: engines.hr_guitar_notes swaps
sys.stdout with contextlib.redirect_stdout, which is process-global and can leave
stdout redirected when two threads interleave; ADTOF's thread safety is unknown.
"""
from __future__ import annotations

import os
import threading
import time
from collections import defaultdict
from typing import Optional

import numpy as np
import soundfile as sf

from . import engines, drums as drums_mod, rhythm, keys, tab
from .events import NoteEvent, DrumEvent
from .rhythm import SUBDIV
from .core import (TranscriptionError, INSTRUMENTS, LOW_CONF, MIN_CONF_STANDARD,
                   GUITAR_RANGE, PIANO_RANGE, _Dominance, _get, _attribution_filter,
                   _drop_harmonic_ghosts, _cross_stem_filter, _merge_overlaps, _note_dict,
                   _pitched_score, _drums_score)

PENDING_TEXT = "Not transcribed yet"
_EPS = 1e-3

_init_lock = threading.Lock()
_engine_locks = {"hr_guitar": threading.Lock(), "adtof": threading.Lock()}


# --------------------------------------------------------------------------- grid
def _jsonf(x, nd=6):
    return round(float(x), nd)


def prepare_grid(mix_wav: str) -> dict:
    """Beat tracking + meter + downbeat on the FULL mix, once. Same decisions as
    transcribe() makes (it only differs in where bar 1 is: here it is the downbeat at
    or before the start of the song, so bar lines do not depend on detected notes)."""
    beats, tempo, duration, binfo = rhythm.track_beats(mix_wav)
    binfo = dict(binfo)
    binfo["used_for"] = "timing grid only (no notes are taken from this audio)"
    warnings, guesses = [], []
    if "fallback" in binfo:
        warnings.append("No steady beat was found, so a fixed 120 BPM grid was used; rhythms may be off.")
    bpb, phase, margin, meter_margin, scores = 4, 0, 0.0, 0.0, None
    try:
        scores = rhythm.beat_features(mix_wav, beats)
        bpb, phase, margin, meter_margin = rhythm.choose_meter_and_phase(scores)
    except Exception as ex:  # pragma: no cover
        binfo["downbeat_error"] = str(ex)
    if meter_margin < 0.3:
        if bpb != 4:
            bpb = 4
            phase = int(np.argmax([scores[p::4].mean() for p in range(4)])) if scores is not None else 0
        guesses.append("Time signature 4/4 is a guess; the recording did not clearly show the meter.")
    else:
        guesses.append(f"Time signature {bpb}/4 was detected from the audio (only 4/4 and 3/4 are considered).")
    if margin < 0.3:
        guesses.append("Bar 1's position is a low-confidence guess; bar lines may be shifted by a beat or two.")
    guesses.append("Rhythms are snapped to a 16th-note grid; triplets and swing are not notated yet.")

    ibi = 60.0 / tempo
    grid = rhythm.extend_grid(beats, -(bpb + 1) * ibi, duration + 2 * bpb * ibi)
    first_idx = int(np.argmin(np.abs(grid - beats[0])))
    phase_ext = (phase + first_idx) % bpb
    # bar 1 = the downbeat at or before t=0 (same 1/4-beat tolerance as rhythm.quantize)
    bar0 = int(np.floor(rhythm.time_to_beat(0.0, grid) + 0.25))
    while bar0 % bpb != phase_ext:
        bar0 -= 1
    bar_idx = list(range(bar0, len(grid), bpb))
    bar_times = []
    for i in bar_idx:
        bar_times.append(float(grid[i]))
        if grid[i] >= duration - _EPS:
            break
    # bar_times[-1] is the end of the last bar (>= duration)
    if bar_times[-1] < duration - _EPS:   # pragma: no cover - grid is extended 2 bars past the end
        raise RuntimeError("beat grid does not reach the end of the song")
    if len(bar_times) < 2:
        bar_times.append(float(grid[bar0 + bpb]))
    return {
        "tempo_bpm": round(float(tempo), 1),
        "beats_per_bar": int(bpb),
        "time_signature": f"{bpb}/4",
        "phase": int(phase_ext),
        "beats": [_jsonf(t) for t in grid],
        "bar0": int(bar0),
        "bar_times": [_jsonf(t) for t in bar_times],
        "duration_s": _jsonf(duration, 4),
        "beat_tracking": {**binfo, "downbeat_margin": round(float(margin), 3),
                          "meter_margin": round(float(meter_margin), 3),
                          "bar1_time": _jsonf(grid[bar0], 4)},
        "guesses": guesses,
        "warnings": warnings,
    }


def _n_measures(grid):
    return len(grid["bar_times"]) - 1


def _measure_range(grid, m):
    """1-based measure m -> its time range clipped to the song."""
    bt, dur = grid["bar_times"], grid["duration_s"]
    a = 0.0 if m == 1 else max(0.0, bt[m - 1])   # audio before bar 1's beat belongs to bar 1
    return a, min(dur, bt[m])


def segment_bars(grid: dict, target_s: float = 8.0) -> list:
    """Whole-bar segments covering the song. bar_from / bar_to are 1-based and inclusive;
    start_s / end_s are clipped to [0, duration]."""
    bt = grid["bar_times"]
    n = _n_measures(grid)
    bar_s = float(np.median(np.diff(bt))) if len(bt) > 1 else 2.0
    per = max(1, int(round(target_s / max(bar_s, 1e-3))))
    segs = []
    b = 1
    while b <= n:
        e = min(n, b + per - 1)
        if n - e < max(1, per // 2) and e < n:   # don't leave a tiny last segment
            e = n
        s0, _ = _measure_range(grid, b)
        _, s1 = _measure_range(grid, e)
        segs.append({"index": len(segs), "bar_from": b, "bar_to": e,
                     "start_s": round(s0, 4), "end_s": round(s1, 4)})
        b = e + 1
    return segs


def cut_segment(wav: str, seg: dict, out_path: str, context_s: float = 1.0,
                src_offset_s: float = 0.0) -> dict:
    """Write the slice of `wav` for segment `seg` plus `context_s` on each side.
    `src_offset_s` is the song time of wav's first sample (if wav is itself a range).
    Returns the arguments for detect_segment: {stem_wav, offset_s, keep_from_s, keep_to_s}."""
    info = sf.info(wav)
    sr = info.samplerate
    t0 = max(src_offset_s, seg["start_s"] - context_s)
    t1 = min(src_offset_s + info.frames / sr, seg["end_s"] + context_s)
    a = int(round((t0 - src_offset_s) * sr))
    b = int(round((t1 - src_offset_s) * sr))
    y, _ = sf.read(wav, start=a, stop=max(a + 1, b), dtype="float32", always_2d=True)
    sf.write(out_path, y, sr)
    return {"stem_wav": out_path, "offset_s": src_offset_s + a / sr,
            "keep_from_s": seg["start_s"], "keep_to_s": seg["end_s"]}


# --------------------------------------------------------------------------- detection
def _dominance(isolation):
    dom_src = _get(isolation, "dominance")
    if dom_src is None:
        dom_src = _get(isolation, "dominance_curve") or _get(isolation, "dominance_json")
    return _Dominance(dom_src, hop_s=float(_get(isolation, "dominance_hop_s", 0.02) or 0.02))


def _warm(fn):
    """Build an lru_cache'd model once, under a lock, so threads don't race to load it."""
    with _init_lock:
        fn()


def _run_engine(instrument, stem, mode):
    """Returns (events, pedal, meta) with times relative to the slice."""
    pedal = []
    if instrument == "drums":
        if drums_mod.adtof_available():
            with _engine_locks["adtof"]:
                events, meta = drums_mod.adtof_drums(stem, mode)
        else:
            events, meta = drums_mod.heuristic_drums(stem, mode)
        return events, pedal, meta
    if instrument == "piano" and engines.transkun_available():
        _warm(lambda: engines._transkun_model(engines.default_device()))
        notes, pedal, meta = engines.transkun_notes(stem)
    elif instrument == "guitar" and engines.hr_guitar_available():
        with _engine_locks["hr_guitar"]:
            notes, meta = engines.hr_guitar_notes(stem, mode)
    else:
        _warm(engines._bp_model)
        notes, meta = engines.basic_pitch_notes(stem, instrument, mode)
    return notes, pedal, meta


def _ev_dict(e, instrument):
    if instrument == "drums":
        return {"kind": "drum", "onset": round(e.onset, 5), "component": e.component,
                "velocity": int(e.velocity), "confidence": round(float(e.confidence), 4),
                "flags": list(e.flags)}
    return {"kind": "note", "onset": round(e.onset, 5), "offset": round(e.offset, 5),
            "pitch": int(e.pitch), "velocity": int(e.velocity),
            "confidence": round(float(e.confidence), 4), "flags": list(e.flags)}


def detect_segment(instrument: str, stem_wav: str, offset_s: float, keep_from_s: float,
                   keep_to_s: float, mode: str = "standard", isolation=None) -> dict:
    """Run the event engine on a short slice of the stem (song time offset_s at its first
    sample), return events with absolute song times whose onset is in
    [keep_from_s, keep_to_s), after the same per-note filters transcribe() applies.

    isolation (optional, dict-like): dominance curve (absolute song times), other_stems
    (wavs aligned with stem_wav, i.e. the same slice), mix_wav (same slice, drums only:
    missing-hit check), confidence / reliable."""
    t_start = time.time()
    instrument = instrument.lower()
    if instrument not in INSTRUMENTS:
        raise ValueError(f"instrument must be one of {INSTRUMENTS}")
    if mode not in ("standard", "sensitive"):
        raise ValueError("mode must be 'standard' or 'sensitive'")
    removed = defaultdict(int)
    out = {"events": [], "engine": {}, "removed": {}, "segment": {
        "offset_s": offset_s, "keep_from_s": keep_from_s, "keep_to_s": keep_to_s}}
    y, sr = sf.read(stem_wav, dtype="float32", always_2d=True)
    rms = float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0
    if not y.size or 20 * np.log10(rms + 1e-12) < -60:
        out["engine"] = {"model": None, "note": "slice is silent; engine not run"}
        out["silent"] = True
        out["timing_s"] = round(time.time() - t_start, 3)
        return out
    del y
    dom = _dominance(isolation)
    iso_conf = _get(isolation, "confidence")
    iso_reliable = _get(isolation, "reliable", True)

    events, pedal, meta = _run_engine(instrument, stem_wav, mode)
    if instrument == "drums":
        mix = _get(isolation, "mix_wav")
        if drums_mod.adtof_available() and mix and os.path.exists(mix):
            from .core import _drum_hits_missing_from_stem
            with _engine_locks["adtof"]:
                rel = [e for e in events if keep_from_s <= e.onset + offset_s < keep_to_s]
                missing = _drum_hits_missing_from_stem(rel, mix, mode)
            out["missing_drum_hits_in_mix"] = missing   # (counts include the context margin)
        for e in events:
            e.onset += offset_s
        events = [e for e in events if keep_from_s <= e.onset < keep_to_s]
        events = _attribution_filter(events, dom, mode, removed, is_drum=True)
    else:
        lo, hi = GUITAR_RANGE if instrument == "guitar" else PIANO_RANGE
        drop_below = MIN_CONF_STANDARD if (mode == "standard" and "Basic Pitch" in meta["model"]) else 0
        kept = []
        for n in events:
            inside = keep_from_s <= n.onset + offset_s < keep_to_s
            if n.confidence < drop_below:
                removed["below_model_confidence"] += inside
            elif n.pitch < lo:
                removed["below_instrument_range"] += inside
            elif n.pitch > hi:
                removed["above_instrument_range"] += inside
            else:
                kept.append(n)
        ghosts = []
        if instrument == "guitar":
            # ghosts are judged with the context notes present, then the window is cut
            before = kept
            kept = _drop_harmonic_ghosts(kept, defaultdict(int))
            ids = {id(n) for n in kept}
            ghosts = [n for n in before if id(n) not in ids]
        # cross-stem check works on the slice's own times (other stems are the same slice)
        kept, checked = _cross_stem_filter(kept, stem_wav, _get(isolation, "other_stems"),
                                           instrument, defaultdict(int))
        for n in kept:
            n.onset += offset_s
            n.offset += offset_s
        inside = [n for n in kept if keep_from_s <= n.onset < keep_to_s]
        # counts only for the kept window (context notes belong to the neighbours)
        for n in ghosts:
            if keep_from_s <= n.onset + offset_s < keep_to_s:
                removed["likely_harmonic_ghost"] += 1
        for n in inside:
            for f in n.flags:
                if f.startswith("possibly_from_"):
                    removed[f"flagged_louder_in_{f[len('possibly_from_'):]}_stem"] += 1
        notes = _attribution_filter(inside, dom, mode, removed)
        if instrument == "piano" and not dom.available() and meta["model"].startswith("Transkun"):
            for n in notes:
                n.confidence = 0.8
            meta = dict(meta)
            meta["confidence_meaning"] += "; no dominance curve was given, so a flat 0.8 is used"
        meta = dict(meta)
        meta["cross_stem_checked_against"] = checked
        events = notes
        for p in pedal:
            p["start"] += offset_s
            p["end"] += offset_s
        out["pedal"] = [{"start": round(p["start"], 5), "end": round(p["end"], 5),
                         "type": p.get("type", "sustain")}
                        for p in pedal if keep_from_s <= p["start"] < keep_to_s]
    if iso_reliable is False or (iso_conf is not None and iso_conf < 0.5):
        scale = float(iso_conf) if iso_conf is not None else 0.5
        for e in events:
            e.confidence *= max(0.2, scale)
    out["events"] = [_ev_dict(e, instrument) for e in sorted(events, key=lambda e: e.onset)]
    out["engine"] = meta
    out["removed"] = {k: int(v) for k, v in removed.items() if v}
    out["timing_s"] = round(time.time() - t_start, 3)
    return out


# --------------------------------------------------------------------------- assembly
def _union(covered):
    rs = []
    for c in covered or []:
        if isinstance(c, dict):
            a, b = c.get("start_s", c.get("start")), c.get("end_s", c.get("end"))
        else:
            a, b = c
        if b > a:
            rs.append((float(a), float(b)))
    rs.sort()
    out = []
    for a, b in rs:
        if out and a <= out[-1][1] + _EPS:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def ready_measures(grid, covered):
    """1-based measures whose whole (song-clipped) time range is inside the union."""
    u = _union(covered)
    ready = []
    for m in range(1, _n_measures(grid) + 1):
        a, b = _measure_range(grid, m)
        if any(x <= a + _EPS and b - _EPS <= y for x, y in u):
            ready.append(m)
    return ready


def _engine_guess(instrument, mode):
    if instrument == "drums":
        return {"model": "ADTOF Frame-RNN (Zehren et al. 2023)" if drums_mod.adtof_available()
                else "heuristic band-energy classifier (no trained model)"}
    if instrument == "piano" and engines.transkun_available():
        return {"model": "Transkun 2.0 (pretrained on MAESTRO, bundled weights, MIT)"}
    if instrument == "guitar" and engines.hr_guitar_available():
        return {"model": "High-resolution guitar transcription (Riley et al. 2024, guitar-fl, MIT)"}
    return {"model": "Spotify Basic Pitch ICASSP-2022 (ONNX)"}


def _quantize_fixed(events, grid_beats, bar0, get_end=True):
    for e in events:
        sb = rhythm.time_to_beat(e.onset, grid_beats) - bar0
        e.start_q = max(0, int(round(sb * SUBDIV)))
        if get_end:
            eb = rhythm.time_to_beat(e.offset, grid_beats) - bar0
            e.dur_q = max(1, int(round(eb * SUBDIV)) - e.start_q)


def _mask_measures(xml, total, pending, bar_q, n_staves, text=PENDING_TEXT, words=True):
    """Make the score exactly `total` measures: measures in `pending` (1-based) keep only
    their attributes / tempo and get hidden whole-bar rests; the first measure of each
    pending run gets a <words> direction. Missing ready measures get visible rests.
    Relies on write_score putting each top-level measure element on its own line."""
    lines = xml.split("\n")
    head, measures, tail = [], [], []
    cur = None
    for ln in lines:
        if ln.startswith("<measure "):
            cur = [ln]
        elif ln == "</measure>":
            cur.append(ln)
            measures.append(cur)
            cur = None
        elif cur is not None:
            cur.append(ln)
        elif measures:
            tail.append(ln)
        else:
            head.append(ln)

    def rests(hidden):
        out = []
        for si in range(n_staves):
            if si:
                out.append(f"<backup><duration>{bar_q}</duration></backup>")
            vis = ' print-object="no"' if hidden else ""
            out.append(f'<note{vis}><rest measure="yes"/><duration>{bar_q}</duration>'
                       f"<voice>{si * 4 + 1}</voice><staff>{si + 1}</staff></note>")
        return out

    out_measures = []
    for m in range(1, total + 1):
        body = measures[m - 1][1:-1] if m <= len(measures) else rests(False)
        if m in pending:
            keep = [ln for ln in body if ln.startswith("<attributes>")
                    or ln.startswith('<direction placement="above"><direction-type><metronome>')]
            if words and (m - 1) not in pending:
                st = "<staff>1</staff>" if n_staves > 1 else ""
                keep.append('<direction placement="above"><direction-type>'
                            f'<words font-style="italic">{text}</words></direction-type>{st}</direction>')
            body = keep + rests(True)
        out_measures.append([f'<measure number="{m}">'] + body + ["</measure>"])
    return "\n".join(head + [ln for ms in out_measures for ln in ms] + tail)


def _as_note(d, src):
    return NoteEvent(onset=float(d["onset"]), offset=float(d.get("offset", d["onset"])),
                     pitch=int(d["pitch"]), velocity=int(d.get("velocity", 80)),
                     confidence=float(d.get("confidence", 1.0)), source=src,
                     flags=list(d.get("flags", [])))


def _as_drum(d, src):
    return DrumEvent(onset=float(d["onset"]), component=d["component"],
                     velocity=int(d.get("velocity", 80)), confidence=float(d.get("confidence", 1.0)),
                     source=src, flags=list(d.get("flags", [])))


def assemble(instrument: str, grid: dict, events: list, covered: list, mode: str = "standard",
             final: bool = False, isolation=None, engine: Optional[dict] = None,
             removed: Optional[dict] = None, pedal: Optional[list] = None) -> dict:
    """Rebuild the score from all events so far on the fixed grid.

    events: event dicts from detect_segment (any order; pedal dicts may be mixed in with
    kind="pedal" or passed as `pedal`). covered: [(start_s, end_s)] or dicts with
    start_s/end_s. engine / removed: optional merged detect_segment metadata."""
    instrument = instrument.lower()
    if instrument not in INSTRUMENTS:
        raise ValueError(f"instrument must be one of {INSTRUMENTS}")
    if isinstance(isolation, (str, os.PathLike)):
        isolation = {"stem_wav": str(isolation)}
    if final and _get(isolation, "status") == "not_detected":
        raise TranscriptionError(
            f"No {instrument} was found in this recording, so there is nothing to transcribe.",
            detail="isolation status not_detected", code="not_detected")
    stem = _get(isolation, "stem_wav") or _get(isolation, "stem_path") or f"{instrument}.wav"
    bpb = int(grid["beats_per_bar"])
    bar_q = bpb * SUBDIV
    tempo = float(grid["tempo_bpm"])
    total = _n_measures(grid)
    ready = ready_measures(grid, covered)
    ready_set = set(ready)
    pending = set(range(1, total + 1)) - ready_set
    gb = np.asarray(grid["beats"], dtype=float)
    bar0 = int(grid["bar0"])
    bt = grid["bar_times"]

    def measure_of(t):
        i = int(np.searchsorted(bt, t, side="right"))
        return min(max(i, 1), total)

    # end (in 16ths) of the ready run each ready measure belongs to
    run_end = {}
    m = total
    end_q = None
    while m >= 1:
        if m in ready_set:
            if end_q is None:
                end_q = m * bar_q
            run_end[m] = end_q
        else:
            end_q = None
        m -= 1

    warnings = list(grid.get("warnings", [])) + list(_get(isolation, "warnings", []) or [])
    guesses = list(grid.get("guesses", []))
    removed = defaultdict(int, removed or {})
    iso_conf = _get(isolation, "confidence")
    iso_reliable = _get(isolation, "reliable", True)
    if iso_reliable is False:
        warnings.append("Isolation was flagged as unreliable; confidence is lowered for every note.")

    pedal_in = list(pedal or [])
    evs = []
    seen = set()
    for d in events:
        if d.get("kind") == "pedal":
            pedal_in.append(d)
            continue
        key = (d.get("kind"), round(float(d["onset"]), 4), d.get("pitch"), d.get("component"))
        if key in seen:   # the same segment delivered twice
            continue
        seen.add(key)
        if measure_of(float(d["onset"])) not in ready_set:
            continue
        evs.append(_as_drum(d, stem) if instrument == "drums" else _as_note(d, stem))

    if final and len(evs) < 4:
        raise TranscriptionError(
            f"Too few clear {instrument} {'hits' if instrument == 'drums' else 'notes'} were found "
            f"in the isolated track to write a trustworthy score.",
            detail=f"{len(evs)} events kept, removed={dict(removed)}", code="too_few_events")

    result = {"instrument": instrument, "mode": mode, "is_simulated": False,
              "source": {"stem_wav": stem, "isolation_model": _get(isolation, "model"),
                         "isolation_confidence": iso_conf, "isolation_reliable": iso_reliable,
                         "streamed": True},
              "engine": engine or _engine_guess(instrument, mode),
              "tempo_bpm": grid["tempo_bpm"], "time_signature": f"{bpb}/4",
              "beat_tracking": grid["beat_tracking"]}

    if instrument == "drums":
        for e in evs:
            e.offset = e.onset
        _quantize_fixed(evs, gb, bar0, get_end=False)
        if drums_mod.adtof_available():
            warnings.append("Crash and ride cymbals are shown as one cymbal, open and closed hi-hat as "
                            "one hi-hat, and toms are not told apart by pitch.")
        else:
            warnings.append("Drum parts are labelled by a simple sound-based classifier, not a trained "
                            "model. Hit timing is more reliable than which drum was hit; every label "
                            "is marked uncertain.")
        result.update(_drums_score(evs, tempo, stem, removed, warnings, bpb))
        out_events = evs
    else:
        _quantize_fixed(evs, gb, bar0, get_end=True)
        for n in evs:   # never let a note ring into a measure that is not transcribed yet
            lim = run_end.get(n.start_q // bar_q + 1, total * bar_q)
            n.dur_q = max(1, min(n.dur_q, lim - n.start_q))
        notes = _merge_overlaps(evs)
        if instrument == "guitar":
            warnings += tab.assign_frets(notes)
            for n in notes:
                if n.string is None:
                    removed["not_playable_on_guitar"] += 1
            notes = [n for n in notes if n.string is not None]
            guesses.append("Standard tuning (E A D G B E) and no capo are assumed.")
            guesses.append("String and fret choices are a playable suggestion; other positions "
                           "are often possible.")
            warnings.append("Bends, slides, hammer-ons, vibrato and muted notes are not detected yet.")
        key = keys.estimate_key(notes)
        if key["confidence"] < 0.3:
            guesses.append(f"Key signature ({key['name']}) is a low-confidence estimate.")
        result["key"] = key
        ped = []
        for p in pedal_in:
            s = float(p.get("start", p.get("onset")))
            e = float(p.get("end", p.get("offset", s)))
            if measure_of(s) not in ready_set:
                continue
            sq = max(0, int(round((rhythm.time_to_beat(s, gb) - bar0) * SUBDIV)))
            eq = max(sq + 1, int(round((rhythm.time_to_beat(e, gb) - bar0) * SUBDIV)))
            eq = min(eq, run_end.get(sq // bar_q + 1, total * bar_q))
            ped.append({"type": "sustain", "start": s, "end": e, "start_q": sq, "end_q": max(sq + 1, eq)})
        ped.sort(key=lambda p: p["start"])
        result.update(_pitched_score(instrument, notes, key, tempo, stem, ped, bpb))
        result["notes"] = [_note_dict(n, instrument) for n in notes]
        result["drum_events"] = []
        result["pedal"] = ped
        out_events = notes

    n_staves = 2 if instrument == "piano" else 1
    for k in ("musicxml", "musicxml_tab"):
        if result.get(k):
            result[k] = _mask_measures(result[k], total, pending, bar_q, n_staves)
    if result.get("notation_report"):
        result["notation_report"]["measures"] = total

    result["removed"] = {k: int(v) for k, v in removed.items() if v}
    result["overall_harmony"] = None
    result["warnings"] = warnings
    result["guesses"] = guesses
    n_low = sum(1 for e in out_events if e.confidence < LOW_CONF)
    result["summary"] = {"events": len(out_events), "low_confidence": n_low,
                         "mean_confidence": round(float(np.mean([e.confidence for e in out_events])), 3)
                         if out_events else None}
    result["measures"] = {"total": total, "ready": ready}
    result["bar_times"] = grid["bar_times"]
    result["duration_s"] = grid["duration_s"]
    result["final"] = bool(final)
    return result
