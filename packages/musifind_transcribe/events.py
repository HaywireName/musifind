"""Shared data structures for the transcription step.

Every event carries `source` so the score can always be traced back to the
isolated stem it came from (spec section 4.4, source provenance).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class NoteEvent:
    onset: float            # seconds, in the isolated stem
    offset: float           # seconds
    pitch: int              # MIDI pitch (sounding)
    velocity: int           # 1..127
    confidence: float       # 0..1, model-derived (see engine docs for meaning)
    source: str             # path of the stem the note was detected in
    # filled in later
    start_q: Optional[int] = None   # quantized start, in 16ths from bar 1 beat 1
    dur_q: Optional[int] = None     # quantized length, in 16ths
    string: Optional[int] = None    # guitar only: 1 = high E ... 6 = low E
    fret: Optional[int] = None
    flags: list = field(default_factory=list)  # e.g. ["low_confidence"]

    def to_dict(self):
        return asdict(self)


# Drum components we can name in notation. ADTOF (if enabled) yields
# kick/snare/tom/hihat/cymbal; the heuristic fallback yields kick/snare/hihat/cymbal.
DRUM_COMPONENTS = ["kick", "snare", "hihat_closed", "hihat_open", "hihat_pedal", "tom_high",
                   "tom_mid", "tom_floor", "crash", "ride", "cymbal", "tom", "unknown"]


@dataclass
class DrumEvent:
    onset: float
    component: str          # one of DRUM_COMPONENTS
    velocity: int
    confidence: float       # confidence in the *classification*; the hit itself may be solid
    source: str
    start_q: Optional[int] = None
    dur_q: Optional[int] = None
    flags: list = field(default_factory=list)
    written_as: Optional[str] = None   # instrument written in the score (e.g. cymbal -> ride)

    def to_dict(self):
        return asdict(self)
