"""MusiFind transcription step: isolated stem -> notes -> quantized score -> MusicXML/MIDI.

Contract (agreed with the web-app thread):

    transcribe(instrument, isolation, mix_wav=None, progress=None, mode="standard",
               out_dir=None, context=None, context_cache_dir=None) -> dict

context: a context.MusicalContext (or its to_dict()) shared by all instruments of a song.
When None it is computed from mix_wav (cached next to the mix), so callers need no change.

Raises TranscriptionError(user_message) when the result would be unreliable, rather
than returning a plausible-looking but invented score.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Callable, Optional

import numpy as np
import soundfile as sf

from . import engines, drums as drums_mod, rhythm, keys, tab, musicxml
from . import context as context_mod
from .events import NoteEvent, DrumEvent
from .musicxml import Head, Chord, LOW_CONF_COLOR

INSTRUMENTS = ("guitar", "piano", "drums")
LOW_CONF = 0.4          # below this a note is drawn in parentheses (and orange)
MIN_CONF_STANDARD = 0.3  # Basic Pitch notes below this are dropped in standard mode
GUITAR_RANGE = (40, 88)      # E2 .. E6 (fret 24 on high E)
PIANO_RANGE = (21, 108)


class TranscriptionError(Exception):
    """user_message is safe to show in the UI; detail is for logs."""

    def __init__(self, user_message: str, detail: str = "", code: str = "unreliable"):
        super().__init__(user_message)
        self.user_message = user_message
        self.detail = detail
        self.code = code


# --------------------------------------------------------------------------- isolation input
def _get(obj, name, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class _Dominance:
    """Per-frame stem dominance (0..1). Accepts a list, an array, a dict with
    values/hop, or a path to such a JSON file."""

    def __init__(self, curve, hop_s=0.02):
        self.values = None
        self.active = None
        self.hop = hop_s
        if curve is None:
            return
        if isinstance(curve, (str, os.PathLike)):
            with open(curve) as f:
                curve = json.load(f)
        self.active = None
        if isinstance(curve, dict):
            if curve.get("active") is not None:
                self.active = np.asarray(curve["active"], dtype=float)
            self.hop = float(curve.get("hop_s", curve.get("hop", curve.get("hop_seconds", hop_s))))
            if self.hop > 1:          # given in ms
                self.hop /= 1000.0
            curve = curve.get("values", curve.get("dominance", curve.get("curve")))
        self.values = np.asarray(curve, dtype=float) if curve is not None else None

    def available(self):
        return self.values is not None and len(self.values) > 0

    def any_active(self, t0, t1):
        """None if no activity flags were given."""
        if self.active is None or not len(self.active):
            return None
        a = int(t0 / self.hop)
        b = max(a + 1, int(np.ceil(t1 / self.hop)))
        seg = self.active[a:b]
        return bool(seg.max() > 0) if len(seg) else None

    def mean(self, t0, t1):
        if not self.available():
            return None
        a = int(t0 / self.hop)
        b = max(a + 1, int(np.ceil(t1 / self.hop)))
        seg = self.values[a:b]
        return float(seg.mean()) if len(seg) else None


# --------------------------------------------------------------------------- helpers
def _progress(cb, frac, msg):
    if cb:
        try:
            cb(float(frac), msg)
        except Exception:
            pass


def _stem_rms_db(path):
    y, _ = sf.read(path, dtype="float32", always_2d=True)
    rms = float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0
    return 20 * np.log10(rms + 1e-12), y.shape[0]


def _attribution_filter(events, dom: _Dominance, mode, removed, is_drum=False):
    """Use the isolation step's per-frame curve.

    Dominance (stem share of the mix) is NOT used to delete notes: a quiet instrument
    playing under a loud band has low dominance but real notes (measured: a 0.15 gate
    deleted 55 of 72 true piano notes on the rock test song, and even a 0.03 floor
    deleted 6). Notes are removed only where the isolation step marks the stem as
    inactive (near silent); low dominance only lowers confidence. Cross-instrument
    leakage is handled per pitch by _cross_stem_filter instead."""
    kept = []
    for e in events:
        end = e.onset + 0.1 if is_drum else min(e.offset, e.onset + 0.15)
        act = dom.any_active(e.onset, end)
        a = dom.mean(e.onset, end)
        if act is False:
            removed["stem_inactive"] += 1
            continue
        if a is not None:
            e.flags.append(f"attribution={a:.2f}")
            e.confidence = float(e.confidence * min(1.0, 0.6 + a))
        kept.append(e)
    return kept


def _drum_hits_missing_from_stem(stem_events, mix_wav, mode, window=0.05):
    """Context check only: run the drum model on the full mix and count hits of each
    component that the isolated-stem transcription does not have. These are never
    added to the score (the mix is not the isolated drums); they only produce a warning."""
    # lower snare/tom thresholds than the stem pass: a quiet snare under a ride reads
    # ~0.06-0.27 on the mix vs <=0.07 on non-snare hits (waltz test song)
    mix_events, _ = drums_mod.adtof_drums(mix_wav, mode, thresholds=[0.22, 0.10, 0.20, 0.22, 0.30])
    have = defaultdict(list)
    for e in stem_events:
        have[e.component].append(e.onset)
    missing = defaultdict(int)
    for e in mix_events:
        if e.component in ("hihat", "cymbal"):
            continue   # only clear kick/snare/tom hits; cymbals bleed into everything
        if not any(abs(t - e.onset) < window for t in have[e.component]):
            missing[e.component] += 1
    return dict(missing)


def _drop_harmonic_ghosts(notes, removed, ratio=0.5, window=0.03):
    """Basic Pitch often adds a weak note an octave / octave+fifth / two octaves above a
    strong one. Drop a note when such a lower note starts within 30 ms and is at least
    2x stronger. Measured on the test set: guitar F1 +0.01 to +0.04, synth -0.01."""
    out = []
    for n in notes:
        ghost = any(m.pitch in (n.pitch - 12, n.pitch - 19, n.pitch - 24)
                    and abs(m.onset - n.onset) < window and n.confidence < ratio * m.confidence
                    for m in notes)
        if ghost:
            removed["likely_harmonic_ghost"] += 1
        else:
            out.append(n)
    return out


PITCHED_SOURCES = ("guitar", "piano", "bass", "other", "vocals")


CROSS_MARGIN_DB = 10.0  # tuned on simulated -11 dB leakage; keeps clean-stem F1 unchanged
CROSS_WEAK_DB = 6.0


def _cross_stem_filter(notes, stem, other_stems, instrument, removed,
                       margin_db=None, weak_db=None):
    """Per-pitch leakage check: mark a note uncertain when another separated stem is much louder
    *at that pitch* around the note's onset AND the note is weak compared with this
    stem's typical note level. The second condition keeps real doubled notes (both
    instruments playing the same pitch), which are loud in both stems."""
    margin_db = CROSS_MARGIN_DB if margin_db is None else margin_db
    weak_db = CROSS_WEAK_DB if weak_db is None else weak_db
    import librosa
    others = {k: v for k, v in (other_stems or {}).items()
              if k in PITCHED_SOURCES and k != instrument and v and os.path.exists(v)}
    if not notes or not others:
        return notes, []
    sr, hop, fmin_midi = 22050, 256, 24

    def cqt_db(path):
        y, _ = librosa.load(path, sr=sr, mono=True)
        C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=librosa.midi_to_hz(fmin_midi),
                               n_bins=84, bins_per_octave=12))
        return librosa.amplitude_to_db(C, ref=1.0)
    mine = cqt_db(stem)
    theirs = {k: cqt_db(v) for k, v in others.items()}
    kept, checked = [], sorted(others)
    levels = []
    for n in notes:
        b = n.pitch - fmin_midi
        f0 = int(n.onset * sr / hop)
        f1 = f0 + max(2, int(0.08 * sr / hop))
        seg = mine[b, f0:f1] if 0 <= b < mine.shape[0] else np.array([])
        levels.append(seg.max() if seg.size else None)
    valid = [x for x in levels if x is not None]
    typical = float(np.median(valid)) if valid else 0.0
    for n, me in zip(notes, levels):
        if me is None:
            kept.append(n)
            continue
        b = n.pitch - fmin_midi
        f0 = int(n.onset * sr / hop)
        f1 = f0 + max(2, int(0.08 * sr / hop))
        culprit = None
        for k, C in theirs.items():
            seg = C[b, f0:f1]
            if seg.size and seg.max() > me + margin_db and me < typical - weak_db:
                culprit = k
        if culprit:
            # Flag, don't delete: on real separated stems deleting cost more true notes
            # than it removed leaked ones (mean F1 0.770 -> 0.749 on the 3 test songs).
            n.flags.append(f"possibly_from_{culprit}")
            n.confidence = min(n.confidence, LOW_CONF * 0.9)
            removed[f"flagged_louder_in_{culprit}_stem"] += 1
        kept.append(n)
    return kept, checked


def _merge_overlaps(notes):
    """Same pitch, overlapping after quantization -> trim the earlier note."""
    by_pitch = defaultdict(list)
    for n in notes:
        by_pitch[n.pitch].append(n)
    out = []
    for p, ns in by_pitch.items():
        ns.sort(key=lambda n: n.start_q)
        for i, n in enumerate(ns):
            if i + 1 < len(ns) and ns[i + 1].start_q < n.start_q + n.dur_q:
                if ns[i + 1].start_q == n.start_q:
                    # duplicate onset: keep the longer/more confident one
                    nxt = ns[i + 1]
                    nxt.dur_q = max(nxt.dur_q, n.dur_q)
                    nxt.confidence = max(nxt.confidence, n.confidence)
                    continue
                n.dur_q = ns[i + 1].start_q - n.start_q
            out.append(n)
    return sorted(out, key=lambda n: (n.start_q, n.pitch))


def _note_dict(n: NoteEvent, instrument):
    d = {"pitch": n.pitch, "start": round(n.onset, 4), "end": round(n.offset, 4),
         "velocity": n.velocity, "confidence": round(n.confidence, 3),
         "start_q": n.start_q, "dur_q": n.dur_q, "flags": n.flags}
    if instrument == "guitar":
        d["string"], d["fret"] = n.string, n.fret
    return d


def _write_midi(path, instrument, notes=None, drum_events=None, pedal=None, tempo=120.0):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    if instrument == "drums":
        inst = pretty_midi.Instrument(program=0, is_drum=True, name="Drums (isolated stem)")
        for e in drum_events:
            inst.notes.append(pretty_midi.Note(velocity=e.velocity, pitch=DRUM_MAP[e.component][2],
                                               start=e.onset, end=e.onset + 0.1))
    else:
        prog = 25 if instrument == "guitar" else 0
        inst = pretty_midi.Instrument(program=prog, name=f"{instrument.title()} (isolated stem)")
        for n in notes:
            inst.notes.append(pretty_midi.Note(velocity=n.velocity, pitch=n.pitch,
                                               start=n.onset, end=max(n.offset, n.onset + 0.02)))
        for p in pedal or []:
            inst.control_changes.append(pretty_midi.ControlChange(64, 127, p["start"]))
            inst.control_changes.append(pretty_midi.ControlChange(64, 0, p["end"]))
    pm.instruments.append(inst)
    pm.write(path)


# component -> (display step, display octave, GM midi note, notehead, voice: 1 hands / 2 feet)
DRUM_MAP = {
    "kick": ("F", 4, 36, None, 2),
    "snare": ("C", 5, 38, None, 1),
    "tom_high": ("E", 5, 48, None, 1),
    "tom_mid": ("D", 5, 47, None, 1),
    "tom": ("D", 5, 47, None, 1),
    "tom_floor": ("A", 4, 43, None, 1),
    "hihat_closed": ("G", 5, 42, "x", 1),
    "hihat_open": ("G", 5, 46, "circle-x", 1),
    "hihat": ("G", 5, 42, "x", 1),
    "crash": ("A", 5, 49, "x", 1),
    "cymbal": ("A", 5, 49, "x", 1),   # ADTOF: crash or ride
    "ride": ("F", 5, 51, "x", 1),
    "unknown": ("B", 4, 38, "triangle", 1),
}
DRUM_NAMES = {"kick": "Bass Drum", "snare": "Snare", "tom_high": "High Tom", "tom_mid": "Mid Tom",
              "tom": "Tom", "tom_floor": "Floor Tom", "hihat_closed": "Closed Hi-Hat",
              "hihat_open": "Open Hi-Hat", "hihat": "Hi-Hat", "crash": "Crash Cymbal",
              "cymbal": "Cymbal (crash/ride)", "ride": "Ride Cymbal", "unknown": "Unclassified hit"}


# --------------------------------------------------------------------------- main entry
def transcribe(instrument: str, isolation, mix_wav: Optional[str] = None,
               progress: Optional[Callable[[float, str], None]] = None,
               mode: str = "standard", out_dir: Optional[str] = None,
               context=None, context_cache_dir: Optional[str] = None) -> dict:
    instrument = instrument.lower()
    if instrument not in INSTRUMENTS:
        raise ValueError(f"instrument must be one of {INSTRUMENTS}")
    if mode not in ("standard", "sensitive"):
        raise ValueError("mode must be 'standard' or 'sensitive'")

    if isinstance(isolation, (str, os.PathLike)):
        isolation = {"stem_wav": str(isolation)}
    stem = _get(isolation, "stem_wav") or _get(isolation, "stem_path")
    if not stem or not os.path.exists(stem):
        raise TranscriptionError("The isolated track is missing, so nothing can be transcribed.",
                                 detail=f"stem_wav={stem!r}", code="missing_stem")
    iso_conf = _get(isolation, "confidence")
    iso_reliable = _get(isolation, "reliable", True)
    dom_src = _get(isolation, "dominance")
    if dom_src is None:
        dom_src = _get(isolation, "dominance_curve") or _get(isolation, "dominance_json")
    dom = _Dominance(dom_src, hop_s=float(_get(isolation, "dominance_hop_s", 0.02) or 0.02))

    warnings = list(_get(isolation, "warnings", []) or [])
    guesses = []
    removed = defaultdict(int)
    source = {"stem_wav": stem, "isolation_model": _get(isolation, "model"),
              "isolation_confidence": iso_conf, "isolation_reliable": iso_reliable,
              "dominance_curve_used": dom.available(),
              "isolation_warnings": list(_get(isolation, "warnings", []) or [])}

    _progress(progress, 0.02, "Checking isolated track")
    db, n_samples = _stem_rms_db(stem)
    if n_samples == 0 or db < -60:
        raise TranscriptionError(
            f"The isolated {instrument} track is nearly silent. The {instrument} may not be in "
            f"this recording, or it could not be separated.", detail=f"stem rms {db:.1f} dBFS",
            code="silent_stem")
    status = _get(isolation, "status")
    source["isolation_status"] = status
    if status == "not_detected":
        raise TranscriptionError(
            f"No {instrument} was found in this recording, so there is nothing to transcribe.",
            detail="isolation status not_detected", code="not_detected")
    if iso_reliable is False:
        warnings.append("Isolation was flagged as unreliable; confidence is lowered for every note.")

    result = {"instrument": instrument, "mode": mode, "is_simulated": False, "source": source}
    pedal = []

    # ---------------------------------------------------------------- 1. detect events
    _progress(progress, 0.08, "Transcribing musical information")
    if instrument == "drums":
        if drums_mod.adtof_available():
            events, meta = drums_mod.adtof_drums(stem, mode)
            if mix_wav and os.path.exists(mix_wav):
                missing = _drum_hits_missing_from_stem(events, mix_wav, mode)
                result["missing_drum_hits_in_mix"] = missing
                if sum(missing.values()) >= 3:
                    parts = ", ".join(f"{v} {k}" for k, v in sorted(missing.items()) if v)
                    warnings.append(f"Some quiet drum hits may be missing ({parts}): they were heard in "
                                    f"the full mix but not in the isolated drum track, so they are not "
                                    f"in the score.")
            warnings.append("Crash and ride cymbals are shown as one cymbal, open and closed hi-hat as "
                            "one hi-hat, and toms are not told apart by pitch.")
        else:
            events, meta = drums_mod.heuristic_drums(stem, mode)
            warnings.append("Drum parts are labelled by a simple sound-based classifier, not a trained "
                            "model. Hit timing is more reliable than which drum was hit; every label "
                            "is marked uncertain.")
        events = _attribution_filter(events, dom, mode, removed, is_drum=True)
    else:
        if instrument == "piano" and engines.transkun_available():
            notes, pedal, meta = engines.transkun_notes(stem)
        elif instrument == "guitar" and engines.hr_guitar_available():
            notes, meta = engines.hr_guitar_notes(stem, mode)
        else:
            notes, meta = engines.basic_pitch_notes(stem, instrument, mode)
        lo, hi = GUITAR_RANGE if instrument == "guitar" else PIANO_RANGE
        kept = []
        drop_below = MIN_CONF_STANDARD if (mode == "standard" and "Basic Pitch" in meta["model"]) else 0
        for n in notes:
            if n.confidence < drop_below:
                removed["below_model_confidence"] += 1
            elif n.pitch < lo:
                removed["below_instrument_range"] += 1   # most often bass leakage on guitar
            elif n.pitch > hi:
                removed["above_instrument_range"] += 1
            else:
                kept.append(n)
        if instrument == "guitar":
            kept = _drop_harmonic_ghosts(kept, removed)
        kept, checked = _cross_stem_filter(kept, stem, _get(isolation, "other_stems"),
                                           instrument, removed)
        source["cross_stem_checked_against"] = checked
        notes = _attribution_filter(kept, dom, mode, removed)
        if instrument == "piano" and not dom.available() and meta["model"].startswith("Transkun"):
            for n in notes:
                n.confidence = 0.8   # no per-note score and no attribution data: neutral value
            meta["confidence_meaning"] += "; no dominance curve was given, so a flat 0.8 is used"
        events = notes
    if iso_reliable is False or (iso_conf is not None and iso_conf < 0.5):
        scale = float(iso_conf) if iso_conf is not None else 0.5
        for e in events:
            e.confidence *= max(0.2, scale)
    result["engine"] = meta

    min_events = 4
    if len(events) < min_events:
        raise TranscriptionError(
            f"Too few clear {instrument} {'hits' if instrument == 'drums' else 'notes'} were found "
            f"in the isolated track to write a trustworthy score.",
            detail=f"{len(events)} events kept, removed={dict(removed)}", code="too_few_events")

    # ---------------------------------------------------------------- 2. rhythm (shared context)
    _progress(progress, 0.55, "Finding tempo and bar lines")
    # Tempo, bar lines, meter, key and chords come from ONE analysis of the full mix
    # (context.analyze, cached per song), so every instrument's score agrees on them.
    beat_src = mix_wav if (mix_wav and os.path.exists(mix_wav)) else stem
    if context is None:
        cache = context_cache_dir or os.path.dirname(os.path.abspath(beat_src))
        try:
            context = context_mod.analyze(beat_src, cache_dir=cache)
        except OSError:
            context = context_mod.analyze(beat_src)
    elif isinstance(context, dict):
        context = context_mod.MusicalContext.from_dict(context)
    ctx = context
    beats, tempo = np.asarray(ctx.beats, float), float(ctx.tempo_bpm)
    binfo = {"method": ctx.info.get("beat_method", "shared song analysis"), "audio": beat_src,
             "used_for": "timing grid only (no notes are taken from this audio)"}
    if "beat_fallback" in ctx.info or len(beats) < 4:
        warnings.append("No steady beat was found, so a fixed 120 BPM grid was used; rhythms may be off.")
        if len(beats) < 4:
            beats = np.arange(0, ctx.duration + 1, 0.5)
            tempo = 120.0
    t_end = max((getattr(e, "offset", e.onset) for e in events), default=0) + 1
    grid = rhythm.extend_grid(beats, min(e.onset for e in events) - 6.0, t_end)
    bpb = int(ctx.beats_per_bar)
    meter = ctx.meter or {}
    margin = float(meter.get("downbeat_confidence", 0.0))
    meter_margin = float(meter.get("confidence", 0.0))
    phase = ctx.downbeat_phase_on(beats)
    num, den = int(meter.get("numerator", bpb)), int(meter.get("denominator", 4))
    if meter_margin < 0.3:
        guesses.append(f"Time signature {num}/{den} is a guess; the recording did not clearly show the meter.")
    else:
        guesses.append(f"Time signature {num}/{den} was detected from the audio.")
    if margin < 0.3:
        guesses.append("Bar 1's position is a low-confidence guess; bar lines may be shifted by a beat or two.")
    if beat_src == stem:
        guesses.append("Tempo and bar lines came from the isolated track alone (no full mix given), "
                       "which is less reliable.")
    guesses.append("Rhythms are snapped to a 16th-note grid; triplets and swing are not notated yet.")
    # convert phase (index into tracked beats) into an index on the extended grid
    first_idx = int(np.argmin(np.abs(grid - beats[0])))
    phase_ext = (phase + first_idx) % bpb
    if instrument == "drums":
        for e in events:
            e.offset = e.onset
    bar0 = rhythm.quantize(events, grid, phase_ext, get_end=(instrument != "drums"),
                           beats_per_bar=bpb)
    margin = round(float(margin), 3)
    result["tempo_bpm"] = round(tempo, 1)
    result["time_signature"] = f"{bpb}/4"
    result["beat_tracking"] = {**binfo, "downbeat_margin": margin,
                               "meter_margin": round(float(meter_margin), 3),
                               "bar1_time": rhythm.bar0_time(grid, bar0)}

    # ---------------------------------------------------------------- 3. score
    _progress(progress, 0.7, "Generating notation")
    files = {}
    if instrument == "drums":
        result.update(_drums_score(events, tempo, stem, removed, warnings, bpb))
    else:
        notes = _merge_overlaps(events)
        if instrument == "guitar":
            warnings += tab.assign_frets(notes)
            unplaced = [n for n in notes if n.string is None]
            for n in unplaced:
                removed["not_playable_on_guitar"] += 1
            notes = [n for n in notes if n.string is not None]
            guesses.append("Standard tuning (E A D G B E) and no capo are assumed.")
            guesses.append("String and fret choices are a playable suggestion; other positions "
                           "are often possible.")
            warnings.append("Bends, slides, hammer-ons, vibrato and muted notes are not detected yet.")
        key = dict(ctx.key)   # one key signature for every instrument, from the whole song
        if len(ctx.key_segments) > 1:
            changes = ", ".join(f"{k['name']} from {k['start']:.0f}s" for k in ctx.key_segments[1:])
            guesses.append(f"The song seems to change key ({changes}); the score keeps one key "
                           f"signature ({key['name']}) and spells notes with accidentals.")
        if key["confidence"] < 0.3:
            guesses.append(f"Key signature ({key['name']}) is a low-confidence estimate.")
        result["key"] = key
        for p in pedal:   # put pedal marks on the same 16th grid as the notes
            p["start_q"] = max(0, int(round((rhythm.time_to_beat(p["start"], grid) - bar0) * rhythm.SUBDIV)))
            p["end_q"] = max(p["start_q"] + 1,
                             int(round((rhythm.time_to_beat(p["end"], grid) - bar0) * rhythm.SUBDIV)))
        result.update(_pitched_score(instrument, notes, key, tempo, stem, pedal, bpb))
        result["notes"] = [_note_dict(n, instrument) for n in notes]
        result["drum_events"] = []
        result["pedal"] = pedal
        events = notes

    result["removed"] = dict(removed)
    # song-level harmony from the full mix (same for every instrument)
    result["overall_harmony"] = {"key": ctx.key, "key_segments": ctx.key_segments,
                                 "chords": [{k: c[k] for k in ("start", "end", "label", "confidence")}
                                            for c in ctx.chords],
                                 "method": ctx.info.get("key_method")}
    result["context"] = {"tempo_bpm": round(float(ctx.tempo_bpm), 2), "meter": ctx.meter,
                         "beats_per_bar": ctx.beats_per_bar, "key": ctx.key}
    result["warnings"] = warnings
    result["guesses"] = guesses
    n_low = sum(1 for e in events if e.confidence < LOW_CONF)
    result["summary"] = {"events": len(events), "low_confidence": n_low,
                         "mean_confidence": round(float(np.mean([e.confidence for e in events])), 3)}

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        files["musicxml"] = os.path.join(out_dir, f"{instrument}.musicxml")
        with open(files["musicxml"], "w") as f:
            f.write(result["musicxml"])
        if result.get("musicxml_tab"):
            files["musicxml_tab"] = os.path.join(out_dir, f"{instrument}_tab.musicxml")
            with open(files["musicxml_tab"], "w") as f:
                f.write(result["musicxml_tab"])
        files["midi"] = os.path.join(out_dir, f"{instrument}.mid")
        if instrument == "drums":
            _write_midi(files["midi"], instrument, drum_events=events, tempo=tempo)
        else:
            _write_midi(files["midi"], instrument, notes=events, pedal=pedal, tempo=tempo)
        result["files"] = files
        with open(os.path.join(out_dir, f"{instrument}.json"), "w") as f:
            json.dump({k: v for k, v in result.items() if not k.startswith("musicxml")}, f, indent=1)
    _progress(progress, 1.0, "Finalizing score")
    return result


def _heads_for(n, instrument, with_tab):
    low = n.confidence < LOW_CONF
    return Head(pitch=n.pitch, string=n.string if with_tab else None,
                fret=n.fret if with_tab else None, low_conf=low,
                color=LOW_CONF_COLOR if low else None)


def _pitched_score(instrument, notes, key, tempo, stem, pedal, bpb):
    src = f"Transcribed only from the isolated {instrument} stem: {os.path.basename(stem)}"
    out = {}
    if instrument == "guitar":
        items = [(n.start_q, n.dur_q, _heads_for(n, instrument, False)) for n in notes]
        xml, rep = musicxml.write_score(
            beats=bpb,
            title="MusiFind transcription", part_name="Guitar", abbreviation="Gtr.",
            staves=[{"clef": ("G", 2, -1), "kind": "pitched", "max_voices": 1,
                     "chords": musicxml.build_chords(items, legato_fill=4)}],
            fifths=key["fifths"], tempo_bpm=tempo, source_note=src)
        items_t = [(n.start_q, n.dur_q, _heads_for(n, instrument, True)) for n in notes]
        xml_t, rep_t = musicxml.write_score(
            beats=bpb,
            title="MusiFind transcription (TAB)", part_name="Guitar", abbreviation="Gtr.",
            staves=[{"clef": ("TAB", 5, 0), "kind": "tab", "max_voices": 1,
                     "chords": musicxml.build_chords(items_t, legato_fill=4)}],
            fifths=key["fifths"], tempo_bpm=tempo, source_note=src, tab_tuning=tab.TUNING_NAMES)
        out.update(musicxml=xml, musicxml_tab=xml_t, notation_report=rep,
                   tuning="E2 A2 D3 G3 B3 E4 (standard)", capo=0,
                   notation_choices=["Guitar is written in one voice: a note that rings over the "
                                     "next chord is shortened in the score (full lengths are in "
                                     "the MIDI and notes list).",
                                     "Gaps of up to one beat between guitar chords are filled "
                                     "(strings assumed to ring), because model note-ends are "
                                     "unreliable for guitar."])
    else:
        rh = [(n.start_q, n.dur_q, _heads_for(n, instrument, False)) for n in notes if n.pitch >= 60]
        lh = [(n.start_q, n.dur_q, _heads_for(n, instrument, False)) for n in notes if n.pitch < 60]
        xml, rep = musicxml.write_score(
            beats=bpb,
            title="MusiFind transcription", part_name="Piano", abbreviation="Pno.",
            staves=[{"clef": ("G", 2, 0), "kind": "pitched", "chords": musicxml.build_chords(rh, legato_fill=2)},
                    {"clef": ("F", 4, 0), "kind": "pitched", "chords": musicxml.build_chords(lh, legato_fill=2),
                     "directions": _pedal_directions(pedal)}],
            fifths=key["fifths"], tempo_bpm=tempo, source_note=src)
        out.update(musicxml=xml, musicxml_tab=None, notation_report=rep,
                   hand_split="Notes from middle C up go on the treble staff, below on the bass "
                              "staff (a simple split, not real hand tracking).")
    return out


def _pedal_directions(pedal):
    out = []
    for p in pedal:
        for q, kind in ((p["start_q"], "start"), (p["end_q"], "stop")):
            out.append((q, f'<direction placement="below"><direction-type><pedal type="{kind}" '
                           f'line="yes"/></direction-type><staff>{{staff}}</staff></direction>'))
    return out


def _drums_score(events, tempo, stem, removed, warnings, bpb):
    # one hit per component per 16th
    seen = {}
    for e in sorted(events, key=lambda e: -e.confidence):
        seen.setdefault((e.start_q, e.component), e)
    events[:] = sorted(seen.values(), key=lambda e: (e.start_q, e.component))
    voices = {1: defaultdict(list), 2: defaultdict(list)}
    for e in events:
        step, octv, midi, head, voice = DRUM_MAP[e.component]
        low = e.confidence < LOW_CONF
        voices[voice][e.start_q].append(Head(display=(step, octv), instrument=f"P1-{e.component}",
                                             notehead=head, low_conf=low,
                                             color=LOW_CONF_COLOR if low else None))
    fixed = []
    for v in (1, 2):
        starts = sorted(voices[v])
        chords = []
        for i, s in enumerate(starts):
            nxt = starts[i + 1] if i + 1 < len(starts) else s + 4
            d = max(1, min(4, nxt - s, 4 - (s % 4) if s % 4 else 4))
            chords.append(Chord(s, d, voices[v][s]))
        fixed.append(chords)
    used = sorted({e.component for e in events})
    instruments = [(f"P1-{c}", DRUM_NAMES[c], DRUM_MAP[c][2]) for c in used]
    xml, rep = musicxml.write_score(
            beats=bpb,
        title="MusiFind transcription", part_name="Drum Set", abbreviation="Dr.",
        staves=[{"clef": ("percussion", 2, 0), "kind": "percussion", "fixed_voices": fixed,
                 "stem": ["up", "down"]}],
        fifths=0, tempo_bpm=tempo, instruments=instruments,
        source_note=f"Transcribed only from the isolated drum stem: {os.path.basename(stem)}")
    drum_events = [{"time": round(e.onset, 4), "component": e.component, "velocity": e.velocity,
                    "confidence": round(e.confidence, 3), "uncertain": e.confidence < LOW_CONF or
                    "heuristic_label" in e.flags, "start_q": e.start_q, "flags": e.flags}
                   for e in events]
    return {"musicxml": xml, "musicxml_tab": None, "notation_report": rep, "notes": [],
            "drum_events": drum_events, "pedal": [], "key": None}
